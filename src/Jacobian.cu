#include "Jacobian.cuh"
#include "JacobianDevice.cuh"
#include "LaunchConfig.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <stdexcept>

// 1. Kernel: one thread = one state. Per-thread arrays: 4 * 8 * MaxNs bytes
// of local memory (c, g, h, wdot).
template <int MaxNs>
__global__ void batch_jacobian_kernel(int n, const double* y, const double* P, const double* rho,
                                      const double* cp, MechanismView m, ThermoView th,
                                      const int* ptr, const int* idx, double* J,
                                      std::size_t state_stride, std::size_t entry_stride)
{
  const std::size_t s = blockIdx.x*blockDim.x + threadIdx.x;

  if (s >= n) return;

  device_batch_reactor_jacobian<MaxNs>(y + (std::size_t)(m.ns+1)*s, 1, P[s], rho[s], cp[s],
                                       m, th, ptr, idx, J + s*state_stride, entry_stride);
}

// 2. Launcher for one MaxNs.
template <int MaxNs>
void launch_jacobian(int n, const double* y, const double* P, const double* rho,
                     const double* cp, const MechanismView& m, const ThermoView& th,
                     const int* ptr, const int* idx, double* J, std::size_t state_stride,
                     std::size_t entry_stride, cudaStream_t stream)
{
  const int block = block_size_for(batch_jacobian_kernel<MaxNs>, n);
  const int grid = (n + block - 1)/block;   // one thread per state
  batch_jacobian_kernel<MaxNs><<<grid, block, 0, stream>>>(n, y, P, rho, cp, m, th, ptr, idx, J,
                                                           state_stride, entry_stride);
  CUDA_CHECK(cudaGetLastError());
}

// 3. The function declared in Jacobian.cuh.
void batch_jacobian(int n, const double* y, const double* P, const double* rho,
                    const double* cp, const MechanismView& m, const ThermoView& th,
                    const int* ptr, const int* idx, double* J, std::size_t state_stride,
                    std::size_t entry_stride, cudaStream_t stream)
{
  if (n == 0)
    return;

  if      (m.ns <=   32) launch_jacobian<32> (n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=   64) launch_jacobian<64> (n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=  128) launch_jacobian<128>(n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=  256) launch_jacobian<256>(n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=  640) launch_jacobian<640>(n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else throw std::invalid_argument("too many species");
}
