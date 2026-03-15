#pragma once

#include <algorithm>
#include <cuda_helpers.h>
#include <cuda_runtime.h>
#include <stdexcept>

template<typename T>
__global__ void kernel_elem_op(const T* a, const T* b, T* out, size_t n, int op) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }

    switch(op) {
        case 0:
          out[idx] = a[idx] + b[idx];
          break;
        case 1:
          out[idx] = a[idx] - b[idx];
          break;
        case 2:
          out[idx] = a[idx] * b[idx];
          break;
        case 3:
          out[idx] = a[idx] / b[idx];
          break;
    }
}

template <typename T> 
class CudaVector {
  public:
    CudaVector() : d_data(nullptr), size_(0), cap_(0) {}
    explicit CudaVector(size_t n) : size_(n), cap_(n) {
        cudaMalloc(&d_data, sizeof(T) * cap_);
    }
    ~CudaVector() {
      if (d_data) {
        cudaFree(d_data);
      }
    }

    CudaVector(const CudaVector &) = delete;
    CudaVector &operator=(const CudaVector &) = delete;
    CudaVector(CudaVector &&o) noexcept : d_data(o.d_data), size_(o.size_), cap_(o.cap_) {
        o.d_data = nullptr; o.size_ = 0; o.cap_ = 0;
    }
    CudaVector& operator=(CudaVector &&o) noexcept {
      if (this != &o) {
        if (d_data) {
          cudaFree(d_data);
        }
        d_data = o.d_data;
        size_ = o.size_;
        cap_ = o.cap_;
        o.d_data = nullptr; o.size_ = 0; o.cap_ = 0;
      }
      return *this;
    }

    size_t size() const { return size_; }
    size_t capacity() const { return cap_; }

    void reserve(size_t new_cap) {
        if (new_cap <= cap_) {
          return;
        }
        T* new_data;
        cudaMalloc(&new_data, new_cap * sizeof(T));
        if (d_data) {
            cudaMemcpy(new_data, d_data, size_ * sizeof(T), cudaMemcpyDeviceToDevice);
            cudaFree(d_data);
        }
        d_data = new_data;
        cap_ = new_cap;
    }
    void push_back(const T &val) {
        if (size_ >= cap_) {
            size_t new_cap = std::max<size_t>(1, cap_ * 2);
            reserve(new_cap);
        }
        cudaMemcpy(d_data + size_, &val, sizeof(T), cudaMemcpyHostToDevice);
        size_++;
    }
    void set(size_t idx, const T &val) {
      if (idx >= size_) {
        throw std::out_of_range("CudaVector::set index");
      }
      cudaMemcpy(d_data + idx, &val, sizeof(T), cudaMemcpyHostToDevice);
    }
    T get(size_t idx) const {
      if (idx >= size_) {
        throw std::out_of_range("CudaVector::get index");
      }
      T val;
      cudaMemcpy(&val, d_data + idx, sizeof(T), cudaMemcpyDeviceToHost);
      return val;
    }

    struct CudaRef {
      T* ptr;
      size_t idx;
      size_t size;

      operator T() const {
        if (idx >= size) {
          throw std::out_of_range("CudaVector::operator[]");
        }
        T val;
        cudaMemcpy(&val, ptr + idx, sizeof(T), cudaMemcpyDeviceToHost);
        return val;
      }

      CudaRef& operator=(T val) {
        if (idx >= size) {
          throw std::out_of_range("CudaVector::operator[]");
        }
        cudaMemcpy(ptr + idx, &val, sizeof(T), cudaMemcpyHostToDevice);
        return *this;
      }
    };

    CudaRef operator[](size_t idx) { return {d_data, idx, size_}; }
    T operator[](size_t idx) const { return get(idx); }

    T *data() { return d_data; }
    const T *data() const { return d_data; }

    CudaVector operator+(const CudaVector& other) const { 
      return elem_op(other, 0);
    }
    CudaVector operator-(const CudaVector& other) const { 
      return elem_op(other, 1);
    }
    CudaVector operator*(const CudaVector& other) const { 
      return elem_op(other, 2);
    }
    CudaVector operator/(const CudaVector& other) const {
      return elem_op(other, 3); 
    }

    void copy_from_host(const T *host_ptr, size_t n) {
      if (n > cap_) {
        reserve(n);
      }
      cudaMemcpy(d_data, host_ptr, n * sizeof(T), cudaMemcpyHostToDevice);
      size_ = n;
    }
    void copy_to_host(T *host_ptr) const {
      cudaMemcpy(host_ptr, d_data, size_ * sizeof(T), cudaMemcpyDeviceToHost);
    }

  private:
    CudaVector elem_op(const CudaVector& other, int op) const {
      if (size_ != other.size_) {
        throw std::runtime_error("Size mismatch in CudaVector");
      }
      CudaVector result(size_);
      int block = 256;
      int grid = (size_ + block - 1) / block;
      kernel_elem_op<<<grid, block>>>(d_data, other.d_data, result.d_data, size_, op);
      cudaDeviceSynchronize();
      return result;
    }
    
    T *d_data;
    size_t size_;
    size_t cap_;
};
