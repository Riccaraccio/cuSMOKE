#include "table_check.h"
#include "cuCommon.cuh"

#include <cuda_runtime.h>

// Copies one table. A grid-stride loop, so any grid covers any length.
template <typename T>
__global__ void copy_table(const T* __restrict__ src, T* __restrict__ dst, int n) {
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    dst[i] = src[i];
}

template <typename T>
static std::vector<T> copy_back_impl(const T* d_table, std::size_t n) {
  std::vector<T> h(n);
  if (n == 0)
    return h;
  T* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(T)));
  const int threads = 128;
  copy_table<<<static_cast<int>((n + threads - 1) / threads), threads>>>(d_table, d_out,
                                                                         static_cast<int>(n));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_out));
  return h;
}

std::vector<double> copy_back(const double* d_table, std::size_t n) {
  return copy_back_impl(d_table, n);
}

std::vector<int> copy_back(const int* d_table, std::size_t n) {
  return copy_back_impl(d_table, n);
}
