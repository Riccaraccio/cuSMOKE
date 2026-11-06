// Toolchain smoke test: a device is visible, a kernel built for the configured
// architectures actually launches on it, and FP64 arithmetic comes back exact.
// It says nothing about cuSMOKE itself; it fails fast when the build or driver is wrong.
#include <cuda_runtime.h>
#include <cstdio>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err_ = (call);                                                  \
    if (err_ != cudaSuccess) {                                                  \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call, \
                   cudaGetErrorString(err_));                                   \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

__global__ void axpy(int n, double a, const double* x, double* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = a * x[i] + y[i];
}

int main() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int runtime = 0, driver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  std::printf("device 0: %s (sm_%d%d), %d device(s); runtime %d, driver %d\n", prop.name,
              prop.major, prop.minor, count, runtime, driver);

  const int n = 1000;
  double hx[n], hy[n];
  for (int i = 0; i < n; ++i) {
    hx[i] = i;
    hy[i] = 1.0;
  }

  double *dx = nullptr, *dy = nullptr;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&dy, n * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(dx, hx, n * sizeof(double), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dy, hy, n * sizeof(double), cudaMemcpyHostToDevice));

  axpy<<<(n + 255) / 256, 256>>>(n, 2.0, dx, dy);
  CUDA_CHECK(cudaGetLastError());  // e.g. "no kernel image": wrong architecture list
  CUDA_CHECK(cudaMemcpy(hy, dy, n * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dy));

  for (int i = 0; i < n; ++i) {
    if (hy[i] != 2.0 * i + 1.0) {  // small integers: exact in FP64
      std::fprintf(stderr, "mismatch at %d: %g\n", i, hy[i]);
      return 1;
    }
  }
  std::printf("smoke test passed\n");
  return 0;
}
