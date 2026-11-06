#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                              \
  do {                                                                                \
    cudaError_t err_ = (call);                                                        \
    if (err_ != cudaSuccess) {                                                        \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, \
                   cudaGetErrorString(err_));                                         \
      std::exit(EXIT_FAILURE);                                                        \
    }                                                                                 \
  } while (0)

// cudaFree for destructors, which must not call exit(): a destructor can run
// during process exit, after the CUDA runtime has been torn down (it then
// returns cudaErrorCudartUnloading and the memory is already released). Other
// errors are reported but not fatal.
inline void cuda_free_noexit(void* p) noexcept {
  const cudaError_t err = cudaFree(p);
  if (err != cudaSuccess && err != cudaErrorCudartUnloading)
    std::fprintf(stderr, "CUDA error in cudaFree (destructor): %s\n", cudaGetErrorString(err));
}
