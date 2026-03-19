#include "gemm.cuh"

#define TILE 16

__global__ void gemm_kernel(float alpha, const float *A, const float *B, float beta, float *C, int M, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0;
    for (int i = 0; i < (K + TILE - 1) / TILE; ++i) {
        int a_col = i * TILE + threadIdx.x;
        int b_row = i * TILE + threadIdx.y;
        if (row < M && a_col < K) {
            As[threadIdx.y][threadIdx.x] = A[row * K + a_col];
        } else {
            As[threadIdx.y][threadIdx.x] = 0;
        }
        if (b_row < K && col < N) {
            Bs[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0;
        }
        __syncthreads();
        for (int j = 0; j < TILE; ++j) {
            sum += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = alpha * sum + beta * C[row * N + col];
    }
}

void gemm_cuda(float alpha, const float *A, const float *B, float beta, float *C, int M, int K, int N) {
    dim3 threadsPerBlock(TILE, TILE);
    dim3 numBlocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_kernel<<<numBlocks, threadsPerBlock>>>(alpha, A, B, beta, C, M, K, N);
}