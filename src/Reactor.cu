#include "Reactor.cuh"
#include "LaunchConfig.cuh"
#include "ReactorDevice.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <stdexcept>

// 1. Kernel: one thread = one state.
template <int MaxNs>
__global__ void batch_rhs_kernel(double t, int n, const double* y, double* dy, const double* P,
                                 const double* rho, const double* cp, MechanismView m,
                                 ThermoView th) {
  const std::size_t s = blockIdx.x * blockDim.x + threadIdx.x;

  if (s >= n)
    return;

  const double* Yd = y + (std::size_t)(m.ns + 1) * s;
  double* dYd = dy + (std::size_t)(m.ns + 1) * s;

  if (rho == nullptr)  // variable rho and cp (batch_rhs checks cp is null too)
    device_batch_reactor_rhs<MaxNs>(t, Yd, dYd, P[s], 0., 0., m, th, 1, 1, {}, true);
  else
    device_batch_reactor_rhs<MaxNs>(t, Yd, dYd, P[s], rho[s], cp[s], m, th, 1, 1);
}

// 2. Launcher for one MaxNs (Kinetics.cu: launch_rates).
template <int MaxNs>
void launch_rhs(double t, int n, const double* y, double* dy, const double* P, const double* rho,
                const double* cp, const MechanismView& m, const ThermoView& th,
                cudaStream_t stream) {
  const int block = block_size_for(batch_rhs_kernel<MaxNs>, n);
  const int grid = (n + block - 1) / block;  // one thread per state
  batch_rhs_kernel<MaxNs><<<grid, block, 0, stream>>>(t, n, y, dy, P, rho, cp, m, th);
  CUDA_CHECK(cudaGetLastError());
}

// 3. The function declared in Reactor.cuh (Kinetics.cu: formation_rates).
void batch_rhs(double t, int n, const double* y, double* dy, const double* P, const double* rho,
               const double* cp, const MechanismView& m, const ThermoView& th,
               cudaStream_t stream) {
  if ((rho == nullptr) != (cp == nullptr))
    throw std::invalid_argument("batch_rhs: rho and cp must be both given or both null");
  if (n == 0)
    return;

  if (m.ns <= 32)
    launch_rhs<32>(t, n, y, dy, P, rho, cp, m, th, stream);
  else if (m.ns <= 64)
    launch_rhs<64>(t, n, y, dy, P, rho, cp, m, th, stream);
  else if (m.ns <= 128)
    launch_rhs<128>(t, n, y, dy, P, rho, cp, m, th, stream);
  else if (m.ns <= 256)
    launch_rhs<256>(t, n, y, dy, P, rho, cp, m, th, stream);
  else if (m.ns <= 640)
    launch_rhs<640>(t, n, y, dy, P, rho, cp, m, th, stream);
  else
    throw std::invalid_argument("too many species");
}
