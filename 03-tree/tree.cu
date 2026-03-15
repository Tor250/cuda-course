#include "cuda_helpers.h"
#include "tree.cuh"
#include <cstdio>
#include <iostream>

__global__ void jumpKernel(int* parent, int* height, bool* changed, int num_vertexes) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_vertexes || parent[v] == -1) {
        return;
    }
    int pp = parent[parent[v]];
    height[v] += height[parent[v]];
    parent[v] = pp;
    if (pp != -1) {
        *changed = true;
    }
}

int *findHeights(const int *parents, int num_vertexes) {
    int *d_parent;
    int *d_height;
    cudaMalloc(&d_parent, num_vertexes * sizeof(int));
    cudaMalloc(&d_height, num_vertexes * sizeof(int));
    cudaMemcpy(d_parent, parents, num_vertexes * sizeof(int), cudaMemcpyHostToDevice);
    int *h_height = (int*)malloc(num_vertexes * sizeof(int));
    for (int i = 0; i < num_vertexes; i++) {
        if (parents[i] == -1) {
            h_height[i] = 0;
        } else {
            h_height[i] = 1;
        }
    }
    cudaMemcpy(d_height, h_height, num_vertexes * sizeof(int), cudaMemcpyHostToDevice);
    free(h_height);
    int threadsPerBlock = 256;
    int numBlocks = (num_vertexes + threadsPerBlock - 1) / threadsPerBlock;
    bool h_changed = true;
    bool *d_changed;
    cudaMalloc(&d_changed, sizeof(bool));
    while (h_changed) {
        h_changed = false;
        cudaMemcpy(d_changed, &h_changed, sizeof(bool), cudaMemcpyHostToDevice);
        jumpKernel<<<numBlocks, threadsPerBlock>>>(d_parent, d_height, d_changed, num_vertexes);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost);
    }
    int *result = (int*)malloc(num_vertexes * sizeof(int));
    cudaMemcpy(result, d_height, num_vertexes * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_parent);
    cudaFree(d_height);
    return result;
}