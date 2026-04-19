#include "lu_decomposition.cuh"
#include <mma.h>
#include <cuda_fp16.h>

using namespace nvcuda;

constexpr int B = 32;

__global__ void factor_panel_kernel(float* A, float* L, float* U, int n, int k) {
    __shared__ float diag[B][B + 1];
    int thread_index = threadIdx.x;
    int tile_size = min(n - k, B);
    for (int i = thread_index; i < tile_size * tile_size; i += 32) {
        diag[i / tile_size][i % tile_size] = A[(k + (i / tile_size)) * n + (k + (i % tile_size))];
    }
    for (int p = 0; p < tile_size; ++p) {
        for (int i = p + thread_index; i < tile_size; i += 32) {
            float val = diag[p][i];
            for (int t = 0; t < p; ++t) {
                val -= diag[p][t] * diag[t][i];
            }
            diag[p][i] = val;
        }
        float piv = diag[p][p];
        for (int i = p + 1 + thread_index; i < tile_size; i += 32) {
            float val = diag[i][p];
            for (int t = 0; t < p; ++t) {
                val -= diag[i][t] * diag[t][p];
            }
            diag[i][p] = val / piv;
        }
        __syncthreads();
    }
    for (int i = k + tile_size + thread_index; i < n; i += 32) {
        for (int j = 0; j < tile_size; ++j) {
            float val1 = A[(k + j) * n + i];
            float val2 = A[i * n + (k + j)];
            for (int t = 0; t < j; ++t) {
                val1 -= diag[j][t] * U[(k + t) * n + i];
                val2 -= L[i * n + k + t] * diag[t][j];
            }
            U[(k + j) * n + i] = val1;
            val2 /= diag[j][j];
            L[i * n + (k + j)] = val2;
        }
    }
    for (int i = thread_index; i < tile_size * tile_size; i += 32) {
        int r = i / tile_size;
        int c = i % tile_size;
        float val = diag[r][c];
        if(r <= c) {
            U[(k + r) * n + (k + c)] = val;
        } else {
            U[(k + r) * n + (k + c)] = 0;
        }
        if (r == c) {
            L[(k + r) * n + (k + c)] = 1;
        } else if (r > c) {
            L[(k + r) * n + (k + c)] = val;
        } else {
            L[(k + r) * n + (k + c)] = 0;
        }
    }
}

__global__ void gemm_update_kernel(float* A, float* L, float* U, int n, int k) {
    int row_base = k + B;
    int col_base = k + B;
    int global_row = row_base + blockIdx.y * B;
    int global_col = col_base + blockIdx.x * B;
    __shared__ half tileL[B * B];
    __shared__ half tileU[B * B];
    __shared__ float tileC[B * B];
    int thread_index = threadIdx.x;
    int warp_id = thread_index >> 5;
    int warp_row = warp_id / 2;
    int warp_col = warp_id % 2;
    for (int i = thread_index; i < B * B; i += blockDim.x) {
        int r = i / B;
        int c = i % B;
        float val_l = 0;
        float val_u = 0;
        if (global_row + r < n && k + c < n) {
            val_l = L[(global_row + r) * n + (k + c)];
        }
        if (k + r < n && global_col + c < n) {
            val_u = U[(k + r) * n + (global_col + c)];
        }
        tileL[i] = (half)val_l;
        tileU[i] = (half)val_u;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0);
    for (int kk = 0; kk < B; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
        int tile_row = warp_row * 16;
        int tile_col = warp_col * 16;
        int a_offset = tile_row * B + kk;
        int b_offset = kk * B + tile_col;
        wmma::load_matrix_sync(a_frag, &tileL[a_offset], B);
        wmma::load_matrix_sync(b_frag, &tileU[b_offset], B);
        wmma::mma_sync(acc, a_frag, b_frag, acc);
    }
    wmma::store_matrix_sync(&tileC[warp_row * 16 * B + warp_col * 16], acc, B, wmma::mem_row_major);

    for (int i = thread_index; i < B * B; i += blockDim.x) {
        int r = i / B;
        int c = i % B;
        if (global_row + r < n && global_col + c < n) {
            A[(global_row + r) * n + (global_col + c)] -= tileC[i];
        }
    }
}

void lu_decomposition(float* A, float* L, float* U, int n) {
    int threadsPerBlock = 128;
    for (int k = 0; k < n; k += B) {
        factor_panel_kernel<<<1, threadsPerBlock>>>(A, L, U, n, k);
        dim3 numBlocks((n - k - 1) / B, (n - k - 1) / B);
        gemm_update_kernel<<<numBlocks, threadsPerBlock>>>(A, L, U, n, k);
    }
}