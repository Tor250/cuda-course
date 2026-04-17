#include "moe.cuh"
#include <cfloat>

__global__ void choose_top_moe_experts_kernel(const float* logits, float* topk_weights, int* topk_indices, int M, int E, int K) {
    int lane = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_global >= M) {
        return;
    }
    const float* row_logits = logits + warp_global * E;
    extern __shared__ float s_mem[];
    float* warp_top_v = &s_mem[warp_in_block * K];
    int* warp_top_i = (int*)&s_mem[(blockDim.x >> 5) * K + warp_in_block * K];
    int* used = warp_top_i; 
    for (int i = lane; i < K; i += 32) {
        used[i] = -1;
    }
    __syncwarp();
    for (int k = 0; k < K; ++k) {
        float local_max = -FLT_MAX;
        int local_index = -1;
        for (int e = lane; e < E; e += 32) {
            float v = row_logits[e];
            bool skip = false;
            for (int j = 0; j < k; j++) {
                if (e == used[j]) {
                    skip = true;
                    break;
                }
            }
            if (!skip && v > local_max) {
                local_max = v;
                local_index = e;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_v = __shfl_xor_sync(0xffffffff, local_max, offset);
            int other_i = __shfl_xor_sync(0xffffffff, local_index, offset);
            if (other_v > local_max) {
                local_max = other_v;
                local_index = other_i;
            }
        }
        if (lane == 0) {
            warp_top_v[k] = local_max;
            warp_top_i[k] = local_index;
        }
        int chosen = __shfl_sync(0xffffffff, local_index, 0);
        used[k] = chosen;
        __syncwarp();
    }
    if (lane == 0) {
        float max_val = warp_top_v[0];
        for (int i = 1; i < K; ++i) {
            if (warp_top_v[i] > max_val) {
                max_val = warp_top_v[i];
            }
        }
        float sum = 0;
        for (int i = 0; i < K; ++i) {
            float ev = expf(warp_top_v[i] - max_val);
            warp_top_v[i] = ev;
            sum += ev;
        }
        float inv = 1 / sum;
        for (int i = 0; i < K; ++i) {
            topk_weights[warp_global * K + i] = warp_top_v[i] * inv;
            topk_indices[warp_global * K + i] = warp_top_i[i];
        }
    }
}

void choose_top_moe_experts(const float* logits, float* topk_weights, int* topk_indices, int M, int E, int K) {
    int threadsPerBlock = 128;
    int numBlocks = (M + 3) / 4; 
    size_t sharedMemSize = (128 / 32) * K * (sizeof(float) + sizeof(int));
    choose_top_moe_experts_kernel<<<numBlocks, threadsPerBlock, sharedMemSize>>>(logits, topk_weights, topk_indices, M, E, K);
}
