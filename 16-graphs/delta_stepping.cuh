#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <limits>

namespace delta_stepping {


__global__ void init_distances_kernel(int* d_distances, int num_vertices, int source) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vertices) {
        return;
    }
    if (idx == source) {
        d_distances[idx] = 0;
    } else {
        d_distances[idx] = 1000000000;
    }
} 


__global__ void kernel_relax_light(int curr_size, const int* d_curr_worklist, const int* d_csr_col_idx, const int* d_csr_row_ptr, const int* d_edge_weight, int* d_distances, int delta, int current_bucket, int* d_counters, int* d_next_worklist, int* d_max_bucket) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= curr_size) {
        return;
    }
    int u = d_curr_worklist[idx];
    if (d_distances[u] / delta != current_bucket) {
        return;
    }
    int edge_start = d_csr_row_ptr[u];
    int edge_end = d_csr_row_ptr[u + 1];
    for(int e = edge_start; e < edge_end; ++e) {
        int v = d_csr_col_idx[e];
        int w = d_edge_weight[e];
        if(w > delta) {
            continue;
        }
        int new_dist = d_distances[u] + w;
        int old_dist = atomicMin(&d_distances[v], new_dist);
        if(new_dist < old_dist) {
            int v_bucket = new_dist / delta;
            atomicMax(d_max_bucket, v_bucket);
            if (new_dist / delta == current_bucket) {
                int pos = atomicAdd(&d_counters[1], 1);
                d_next_worklist[pos] = v;
            }
        }
    }
}

__global__ void kernel_collect_heavy(int num_vertices, int delta, int current_bucket, const int* d_distances, int* d_heavy_worklist, int* d_counters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= num_vertices) {
        return;
    }
    if (d_distances[idx] / delta == current_bucket) {
        int pos = atomicAdd(&d_counters[2], 1);
        d_heavy_worklist[pos] = idx;
    }
}

__global__ void kernel_relax_heavy(int heavy_size, const int* d_heavy_worklist, const int* d_csr_col_idx, const int* d_csr_row_ptr, const int* d_edge_weight, int* d_distances, int delta, int* d_max_bucket) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= heavy_size) {
        return;
    }
    int u = d_heavy_worklist[idx];
    int edge_start = d_csr_row_ptr[u];
    int edge_end = d_csr_row_ptr[u + 1];
    for(int e = edge_start; e < edge_end; ++e) {
        int v = d_csr_col_idx[e];
        int w = d_edge_weight[e];
        if(w <= delta) {
            continue;
        }
        int new_dist = d_distances[u] + w;
        int old_dist = atomicMin(&d_distances[v], new_dist);
        if (new_dist < old_dist) {
            int v_bucket = new_dist / delta;
            atomicMax(d_max_bucket, v_bucket);
        }
    }
}

__global__ void kernel_find_active_bucket(int num_vertices, const int* d_distances, int delta, int current_bucket, int* d_counters, int* d_curr_worklist) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vertices) {
        return;
    }
    if(d_distances[idx] / delta == current_bucket) {
        int pos = atomicAdd(&d_counters[0], 1);
        d_curr_worklist[pos] = idx;
    }
}


inline void shortest_paths(int num_vertices, const int* csr_row_ptr, const int* csr_col_idx,
                           const int* edge_weight, int source, int delta, int* distances_out) {
    int threadsPerBlock = 256;
    int numBlocks = (num_vertices + threadsPerBlock - 1) / threadsPerBlock;
    int num_edges = csr_row_ptr[num_vertices];
    int* d_csr_row_ptr;
    int* d_csr_col_idx;
    int* d_edge_weight;
    cudaMalloc(&d_csr_row_ptr, (num_vertices + 1) * sizeof(int));
    cudaMalloc(&d_csr_col_idx, num_edges * sizeof(int));
    cudaMalloc(&d_edge_weight, num_edges * sizeof(int));
    cudaMemcpy(d_csr_row_ptr, csr_row_ptr, (num_vertices + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csr_col_idx, csr_col_idx, num_edges * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_edge_weight, edge_weight, num_edges * sizeof(int), cudaMemcpyHostToDevice);
    int* d_distances;
    int* d_curr_worklist;
    int* d_next_worklist;
    int* d_heavy_worklist;
    int* d_counters;
    int h_counters[] = {1, 0, 0};
    cudaMalloc(&d_distances, num_vertices * sizeof(int));
    cudaMalloc(&d_curr_worklist, num_vertices * sizeof(int));
    cudaMalloc(&d_next_worklist, num_vertices * sizeof(int));
    cudaMalloc(&d_heavy_worklist, num_vertices * sizeof(int));
    cudaMalloc(&d_counters, 3 * sizeof(int));
    cudaMemcpy(d_counters, h_counters, 3 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_curr_worklist, &source, sizeof(int), cudaMemcpyHostToDevice);
    init_distances_kernel<<<numBlocks, threadsPerBlock>>> (d_distances, num_vertices, source);
    int current_bucket = 0;
    int curr_size = 1;
    int max_bucket = 0;
    int* d_max_bucket;
    cudaMalloc(&d_max_bucket, sizeof(int));
    cudaMemset(d_max_bucket, 0, sizeof(int));
    while (current_bucket <= max_bucket) {
        int zero = 0;
        cudaMemcpy(&d_counters[2], &zero, sizeof(int), cudaMemcpyHostToDevice);
        while (curr_size > 0) {
            cudaMemcpy(&d_counters[1], &zero, sizeof(int), cudaMemcpyHostToDevice);
            int lightBlocks = (curr_size + threadsPerBlock - 1) / threadsPerBlock;
            kernel_relax_light<<<lightBlocks, threadsPerBlock>>>(curr_size, d_curr_worklist, d_csr_col_idx, d_csr_row_ptr, d_edge_weight, d_distances, delta, current_bucket, d_counters, d_next_worklist, d_max_bucket);
            cudaMemcpy(&curr_size, &d_counters[1], sizeof(int), cudaMemcpyDeviceToHost);
            std::swap(d_curr_worklist, d_next_worklist);
        }
        kernel_collect_heavy<<<numBlocks, threadsPerBlock>>>(num_vertices, delta, current_bucket, d_distances, d_heavy_worklist, d_counters);
        int heavy_size;
        cudaMemcpy(&heavy_size, &d_counters[2], sizeof(int), cudaMemcpyDeviceToHost);
        if(heavy_size > 0) {
            int heavyBlocks = (heavy_size + threadsPerBlock - 1) / threadsPerBlock;
            kernel_relax_heavy<<<heavyBlocks, threadsPerBlock>>>(heavy_size, d_heavy_worklist, d_csr_col_idx, d_csr_row_ptr, d_edge_weight, d_distances, delta, d_max_bucket);
        }
        current_bucket++;
        cudaMemcpy(&d_counters[0], &zero, sizeof(int), cudaMemcpyHostToDevice);
        kernel_find_active_bucket<<<numBlocks, threadsPerBlock>>>(num_vertices, d_distances, delta, current_bucket, d_counters, d_curr_worklist);
        cudaMemcpy(&curr_size, &d_counters[0], sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&max_bucket, d_max_bucket, sizeof(int), cudaMemcpyDeviceToHost);
    }
    cudaMemcpy(distances_out, d_distances, num_vertices * sizeof(int), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    cudaFree(d_csr_row_ptr);
    cudaFree(d_counters);
    cudaFree(d_csr_col_idx);
    cudaFree(d_curr_worklist);
    cudaFree(d_distances);
    cudaFree(d_edge_weight);
    cudaFree(d_next_worklist);
    cudaFree(d_heavy_worklist);
    cudaFree(d_max_bucket);
}

}  // namespace delta_stepping
