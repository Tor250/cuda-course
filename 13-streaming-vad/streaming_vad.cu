#include <cuda_runtime.h>
#include "streaming_vad.cuh"

__device__ float warpMax(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__global__ void vad_kernel_optimized(const float* input, unsigned char* output, int chunk_index, float threshold, int n) {
    extern __shared__ float sdata[];
    int thread_index = threadIdx.x;
    int warp_id = thread_index / 32;
    int lane_id = thread_index % 32;
    float local_max = 0;
    for (int i = thread_index; i < n; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(input[i]));
    }
    local_max = warpMax(local_max);
    if (lane_id == 0) {
        sdata[warp_id] = local_max;
    }
    __syncthreads();
    if (warp_id == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        float final_max = 0;
        if (thread_index < num_warps) {
            final_max = sdata[thread_index];
        }
        final_max = warpMax(final_max);
        if (thread_index == 0) {
            if(final_max >= threshold) {
                output[chunk_index] = 1;
            } else {
                output[chunk_index] = 0;
            }
        }
    }
}

void run_streaming_vad(const float *host_input, unsigned char *host_vad,
                       int num_chunks, int samples_per_chunk, float threshold,
                       int num_streams) {
    cudaStream_t* streams = new cudaStream_t[num_streams];
    float** d_chunks = new float*[num_streams];
    unsigned char* d_flags = nullptr;
    cudaMalloc(&d_flags, num_streams * sizeof(unsigned char));
    for (int i = 0; i < num_streams; ++i) {
        cudaStreamCreate(&streams[i]);
        cudaMalloc(&d_chunks[i], samples_per_chunk * sizeof(float));
    }
    int threadsPerBlock = 256; 
    size_t smem_size = (threadsPerBlock / 32) * sizeof(float);
    for (int i = 0; i < num_chunks; i += num_streams) {
        int current_batch = min(num_streams, num_chunks - i);
        for (int s = 0; s < current_batch; ++s) {
            int chunk_index = i + s;
            cudaMemcpyAsync(d_chunks[s], host_input + chunk_index * samples_per_chunk, samples_per_chunk * sizeof(float), cudaMemcpyHostToDevice, streams[s]);
            vad_kernel_optimized<<<1, threadsPerBlock, smem_size, streams[s]>>>(d_chunks[s], d_flags, s, threshold, samples_per_chunk);
        }
        for (int s = 0; s < current_batch; ++s) {
            cudaStreamSynchronize(streams[s]);
        }
        cudaMemcpy(host_vad + i, d_flags, current_batch * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    }
    for (int i = 0; i < num_streams; ++i) {
        cudaStreamDestroy(streams[i]);
        cudaFree(d_chunks[i]);
    }
    cudaFree(d_flags);
    delete[] streams;
    delete[] d_chunks;
}