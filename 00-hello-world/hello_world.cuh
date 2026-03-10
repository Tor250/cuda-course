#pragma once

#include <cstdio>
#include <stdexcept>

#include <cuda_device_runtime_api.h>
#include <cuda_helpers.h>

__global__ void hello_world_cuda() {
    printf("Hello, world!");
}

void CallHelloWorld() {
    hello_world_cuda<<<1, 1>>>();
    cudaDeviceSynchronize();
}
