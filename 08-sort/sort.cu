#include "sort.cuh"
#include <cuda_runtime.h>

int next_2_pow(int x) {
    int p = 1;
    while (p < x) {
        p <<= 1;
    }
    return p;
}

__global__ void fill_kernel(int* data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] = INT_MAX;
    }
}

__global__ void bitonic_step(int *data, int j, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int i_xor_j = i ^ j;
    if (i_xor_j > i && i_xor_j < n) {
        if ((i & k) == 0) {
            if (data[i] > data[i_xor_j]) {
                int tmp = data[i];
                data[i] = data[i_xor_j];
                data[i_xor_j] = tmp;
            }
        } else {
            if (data[i] < data[i_xor_j]) {
                int tmp = data[i];
                data[i] = data[i_xor_j];
                data[i_xor_j] = tmp;
            }
        }
    }
}

void device_sort_int(int* d_data, int n) {
    int new_n = next_2_pow(n);
    int *d_buf;
    int threadsPerBlock = 256;
    if (new_n != n) {
        cudaMalloc(&d_buf, new_n * sizeof(int));
        cudaMemcpy(d_buf, d_data, n * sizeof(int), cudaMemcpyDeviceToDevice);
        int numBlocks = (new_n - n + threadsPerBlock - 1) / threadsPerBlock;
        fill_kernel<<<numBlocks, threadsPerBlock>>>(d_buf + n, new_n - n);
    } else {
        d_buf = d_data;
    }
    int numBlocks = (new_n + threadsPerBlock - 1) / threadsPerBlock;
    for (int k = 2; k <= new_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            bitonic_step<<<numBlocks, threadsPerBlock>>>(d_buf, j, k, new_n);
        }
    }
    if (new_n != n) {
        cudaMemcpy(d_data, d_buf, n * sizeof(int), cudaMemcpyDeviceToDevice);
        cudaFree(d_buf);
    }
}