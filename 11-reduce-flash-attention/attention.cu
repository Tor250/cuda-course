#include "attention.cuh"
#include <cfloat>

__global__ void flash_attention_kernel(const float* Q, const float* K, const float* V, float* O, int N, int d) {
    const int BC = 4;
    const int THREADS_PER_ROW = 8;
    const int D_RES = 4;
    int thread_index = threadIdx.x;
    int warp_id = thread_index / 32;
    int lane_id = thread_index % 32;
    int row_in_warp = lane_id / THREADS_PER_ROW;
    int lane_in_row = lane_id % THREADS_PER_ROW;
    int global_row = (blockIdx.x * (blockDim.x / 32) + warp_id) * 4 + row_in_warp;
    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = smem + d * BC;
    float m_i = -FLT_MAX;
    float l_i = 0;
    float o_local[D_RES] = {0};
    float q_local[D_RES];
    if (global_row < N) {
        int base_q = global_row * d + lane_in_row * D_RES;
        for (int k = 0; k < D_RES; ++k) {
            q_local[k] = Q[base_q + k];
        }
    }
    const float inv_sqrt_d = rsqrtf((float)d);
    for (int j = 0; j < N; j += BC) {
        int cur_bc = min(BC, N - j);
        for (int i = thread_index; i < d * cur_bc; i += blockDim.x) {
            int feat = i / cur_bc;
            int col = i - feat * cur_bc;
            sK[feat * BC + col] = K[feat * N + j + col];
        }
        for (int i = thread_index; i < cur_bc * d; i += blockDim.x) {
            int row = i / d;
            int col = i - row * d;
            sV[row * d + col] = V[(j + row) * d + col];
        }
        __syncthreads();
        if (global_row < N) {
            float m_prev = m_i;
            float l_prev = l_i;
            for (int jj = 0; jj < cur_bc; ++jj) {
                float score = 0;
                score += q_local[0] * sK[(lane_in_row * D_RES + 0) * BC + jj];
                score += q_local[1] * sK[(lane_in_row * D_RES + 1) * BC + jj];
                score += q_local[2] * sK[(lane_in_row * D_RES + 2) * BC + jj];
                score += q_local[3] * sK[(lane_in_row * D_RES + 3) * BC + jj];
                score += __shfl_xor_sync(0xffffffff, score, 4);
                score += __shfl_xor_sync(0xffffffff, score, 2);
                score += __shfl_xor_sync(0xffffffff, score, 1);
                score *= inv_sqrt_d;
                float m_curr = fmaxf(m_prev, score);
                float a = expf(m_prev - m_curr);
                float b = expf(score - m_curr);
                l_i = l_prev * a + b;
                for (int k = 0; k < D_RES; ++k) {
                    float v_val = sV[jj * d + lane_in_row * D_RES + k];
                    o_local[k] = o_local[k] * a + b * v_val;
                }
                m_prev = m_curr;
                l_prev = l_i;
                m_i = m_curr;
            }
        }
    }
    if (global_row < N) {
        float inv_l = 1 / l_i;
        int base_o = global_row * d + lane_in_row * D_RES;
        for (int k = 0; k < D_RES; ++k) {
            O[base_o + k] = o_local[k] * inv_l;
        }
    }
}

void flash_attention(const float* Q, const float* K, const float* V, float* O, int N, int d) {
    int threadsPerBlock = 128;
    int warpsPerBlock = threadsPerBlock / 32;
    int numBlocks = (N + warpsPerBlock * 4 - 1) / (warpsPerBlock * 4);
    size_t sharedMemSize = (2 * 4 * d) * sizeof(float);
    flash_attention_kernel<<<numBlocks, threadsPerBlock, sharedMemSize>>>(Q, K, V, O, N, d);
}