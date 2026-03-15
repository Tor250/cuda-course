#include "binary_image.cuh"

#include <climits>
#include <cstdio>
#include <iostream>

Matrix allocMatrixHost(size_t n, size_t m) {
    Matrix matrix;
    matrix.N = n;
    matrix.M = m;
    matrix.data = (int*)malloc(sizeof(int) * n * m);
    return matrix;
}

Matrix allocMatrixDevice(size_t n, size_t m) {
    Matrix matrix;
    matrix.N = n;
    matrix.M = m;
    cudaMalloc(&matrix.data, sizeof(int) * n * m);
    return matrix;
}

void copyMatrixHostToDevice(const Matrix &src_matrix, Matrix &dst_matrix) {
    cudaMemcpy(dst_matrix.data, src_matrix.data, sizeof(int) * src_matrix.N * src_matrix.M, cudaMemcpyHostToDevice);
}

void copyMatrixDeviceToHost(const Matrix &src_matrix, Matrix &dst_matrix) {
    cudaMemcpy(dst_matrix.data, src_matrix.data, sizeof(int) * src_matrix.N * src_matrix.M, cudaMemcpyDeviceToHost);
}

void freeMatrixHost(Matrix &matrix) {
    free(matrix.data);
    matrix.data = nullptr;
}

void freeMatrixDevice(Matrix &matrix) {
    cudaFree(matrix.data);
    matrix.data = nullptr;
}

__global__ void findNearestOnesKernel(Matrix src_matrix, Matrix dst_matrix) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= src_matrix.N || j >= src_matrix.M) {
        return;
    }
    int index = i * src_matrix.M + j;
    int maxd = max(src_matrix.N, src_matrix.M);
    for (int d = 0; d < maxd; ++d) {
        if (j - d >= 0 && src_matrix.data[i * src_matrix.M + (j - d)] == 1) {
            dst_matrix.data[index] = d;
            return;
        }
        if (j + d < src_matrix.M && src_matrix.data[i * src_matrix.M + (j + d)] == 1) {
            dst_matrix.data[index] = d;
            return;
        }
        if (i - d >= 0 && src_matrix.data[(i - d) * src_matrix.M + j] == 1) {
            dst_matrix.data[index] = d;
            return;
        }
        if (i + d < src_matrix.N && src_matrix.data[(i + d) * src_matrix.M + j] == 1) {
            dst_matrix.data[index] = d;
            return;
        }
    }
    dst_matrix.data[index] = -1;
}

Matrix findNearestOnes(const Matrix &src_matrix) {
    Matrix result = allocMatrixDevice(src_matrix.N, src_matrix.M);
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((src_matrix.M + threadsPerBlock.x - 1) / threadsPerBlock.x, (src_matrix.N + threadsPerBlock.y - 1) / threadsPerBlock.y);
    findNearestOnesKernel<<<numBlocks, threadsPerBlock>>>(src_matrix, result);
    cudaDeviceSynchronize();
    return result;
}

Matrix solve(const Matrix &src_matrix) {
    Matrix device_src = allocMatrixDevice(src_matrix.N, src_matrix.M);
    copyMatrixHostToDevice(src_matrix, device_src);
    Matrix device_result = findNearestOnes(device_src);
    Matrix host_result = allocMatrixHost(src_matrix.N, src_matrix.M);
    copyMatrixDeviceToHost(device_result, host_result);
    freeMatrixDevice(device_src);
    freeMatrixDevice(device_result);
    return host_result;
}