#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

// A failed CUDA call. CUDA_CHECK throws it instead of ending the process, so
// that a library call can report the error: the C API returns it as
// CUSMOKE_ERROR_CUDA (an MPI rank that cannot get the GPU, e.g. past the MPS
// client limit, can then stop the whole run). A program that does not catch
// it ends in std::terminate, which prints the message.
struct CudaError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#define CUDA_CHECK(call)                                                                \
  do {                                                                                  \
    cudaError_t err_ = (call);                                                          \
    if (err_ != cudaSuccess)                                                            \
      throw CudaError(std::string("CUDA error ") + #call + " at " + __FILE__ + ":"      \
                      + std::to_string(__LINE__) + ": " + cudaGetErrorString(err_));    \
  } while (0)

// cudaFree for destructors, which must not throw: a destructor can run
// during process exit, after the CUDA runtime has been torn down (it then
// returns cudaErrorCudartUnloading and the memory is already released). Other
// errors are reported but not fatal.
inline void cuda_free_noexit(void* p) noexcept {
  const cudaError_t err = cudaFree(p);
  if (err != cudaSuccess && err != cudaErrorCudartUnloading)
    std::fprintf(stderr, "CUDA error in cudaFree (destructor): %s\n", cudaGetErrorString(err));
}
