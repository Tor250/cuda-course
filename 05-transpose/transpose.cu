#include "transpose.cuh"

#define TILE 32

__global__ void transpose_kernel(const float *in, float *out, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
    }
    __syncthreads();
    int transposed_x = blockIdx.y * TILE + threadIdx.x;
    int transposed_y = blockIdx.x * TILE + threadIdx.y;
    if (transposed_x < rows && transposed_y < cols) {
        out[transposed_y * rows + transposed_x] = tile[threadIdx.x][threadIdx.y];
    }
}

void transpose_cuda(const float *in, float *out, int rows, int cols) {
    dim3 threadsPerBlock(TILE, TILE);
    dim3 numBlocks((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_kernel<<<numBlocks, threadsPerBlock>>>(in, out, rows, cols);
}