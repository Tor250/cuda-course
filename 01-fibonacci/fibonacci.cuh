#pragma once

#include <cstdio>
#include <cuda_helpers.h>
#include <cuda_runtime.h>

__host__ __device__ int fib(int n) {
    if (n <= 1) {
        return n;
    } else {
        int a = 0, b = 1;
        for (int i = 2; i <= n; ++i) {
            int next = a + b;
            a = b;
            b = next;
        }
        return b;
    }
}

__global__ void print_fibonacci_kernel(int count) {
    int total_threads = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += total_threads) {
        printf("%d\n", fib(i));
    }
}

void run_print_fibonacci(int count, int grid_dim, int block_dim) {
    print_fibonacci_kernel<<<grid_dim, block_dim>>> (count);
    cudaDeviceSynchronize();
}
