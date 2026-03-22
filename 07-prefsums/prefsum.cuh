// gpu_gems_scan.cu
#include <cassert>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

__inline__ __device__
float warp_scan(float val, int lane) {
    for (int offset = 1; offset < 32; offset <<= 1) {
        float n = __shfl_up_sync(0xffffffff, val, offset);
        if (lane >= offset) {
            val += n;
        }
    }
    return val;
}

__global__ void scan_block_fast(const float* in, float* out, float* block_sums, int n) {
    int thread_id = threadIdx.x;
    int index = blockIdx.x * blockDim.x + thread_id;
    float val = 0;
    if (index < n) {
        val = in[index];
    }
    int lane = thread_id & 31;
    val = warp_scan(val, lane);
    __shared__ float warp_sums[32];
    int warp_id = thread_id >> 5;
    if (lane == 31) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wval = 0;
        if (lane < blockDim.x / 32) {
            wval = warp_sums[lane];
        }
        wval = warp_scan(wval, lane);
        warp_sums[lane] = wval;
    }
    __syncthreads();
    if (warp_id > 0) {
        val += warp_sums[warp_id - 1];
    }
    if (index < n) {
        out[index] = val - in[index];
    }
    if (thread_id == blockDim.x - 1) {
        block_sums[blockIdx.x] = val;
    }
}

__global__ void add_offsets(float* out, const float* offsets, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        out[index] += offsets[blockIdx.x];
    }
}

void exclusive_scan_cuda(float *d_out, const float *d_in, int n) {
    int threadsPerBlock = 256;
    int numBlocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    float *d_block_sums;
    float *d_block_offsets;
    cudaMalloc(&d_block_sums, numBlocks * sizeof(float));
    scan_block_fast<<<numBlocks, threadsPerBlock>>>(d_in, d_out, d_block_sums, n);
    if (numBlocks > 1) {
        cudaMalloc(&d_block_offsets, numBlocks * sizeof(float));
        exclusive_scan_cuda(d_block_offsets, d_block_sums, numBlocks);
        add_offsets<<<numBlocks, threadsPerBlock>>>(d_out, d_block_offsets, n);
        cudaFree(d_block_offsets);
    }
    cudaFree(d_block_sums);
}