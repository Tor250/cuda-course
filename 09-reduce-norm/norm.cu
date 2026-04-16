#include "norm.cuh"

__inline__ __device__ float warp_reduce_sum(float value) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    return value;
}


__inline__ __device__ float block_reduce_sum(float value) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int warp_index = threadIdx.x >> 5;
    value = warp_reduce_sum(value);
    if (lane == 0) {
        shared[warp_index] = value;
    }
    __syncthreads();
    value = 0;
    if (warp_index == 0) {
        value = shared[lane];
        value = warp_reduce_sum(value);
    }
    return value;
}

__global__ void rms_reduce_kernel(const float* input, float* partial, int N) {
    float sum = 0;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = index; i < N; i += stride) {
        float v = input[i];
        sum += v * v;
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = sum;
    }
}

__global__ void final_and_norm_kernel(const float* input, float* output, const float* partial, float gamma, float beta, int N, float eps) {
    __shared__ float norm_factor;
    int thread_index = threadIdx.x;
    float sum = 0;
    int numBlocks = gridDim.x;
    for (int i = thread_index; i < numBlocks; i += blockDim.x) {
        sum += partial[i];
    }
    sum = block_reduce_sum(sum);
    if (thread_index == 0) {
        float mean_sq = sum / N;
        norm_factor = gamma * rsqrtf(mean_sq + eps);
    }
    __syncthreads();
    int index = blockIdx.x * blockDim.x + thread_index;
    int stride = blockDim.x * gridDim.x;
    for (int i = index; i < N; i += stride) {
        output[i] = input[i] * norm_factor + beta;
    }
}

void solve(const float* input, float gamma, float beta, float* output, int N, float eps) {
    int threadsPerBlock = 256;
    int numBlocks = min((N + threadsPerBlock - 1) / threadsPerBlock, 128);
    float* d_partial;
    cudaMalloc(&d_partial, numBlocks * sizeof(float));
    rms_reduce_kernel<<<numBlocks, threadsPerBlock>>>(input, d_partial, N);
    final_and_norm_kernel<<<numBlocks, threadsPerBlock>>>(input, output, d_partial, gamma, beta, N, eps);
    cudaDeviceSynchronize();
    cudaFree(d_partial);
}