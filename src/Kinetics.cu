// Rates of progress, formation rates and heat release on the GPU (M1.4-M1.5).
// Interface: Kinetics.cuh. Formulas: KineticsDevice.cuh. Layout: docs/layout.md,
// "Kinetics evaluation".
//
// Thread-per-state (guide ch. 9): thread s evaluates every reaction for state
// s, so all lanes of a warp are on the same reaction at the same time. Table
// reads are warp-uniform, and branches on the reaction family never diverge.
#include "Kinetics.cuh"
#include "KineticsDevice.cuh"
#include "LaunchConfig.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <stdexcept>

// MaxNs sizes the per-thread arrays (local memory, 3 * 8 * MaxNs bytes per
// thread); the loops run to b.ns <= MaxNs. See formation_rates for the sizes.
template <int MaxNs>
__global__ void formation_rates_kernel(BatchView b, MechanismView m, ThermoView th, double* q_out) {
  const std::size_t s = blockIdx.x * blockDim.x + threadIdx.x;

  if (s >= b.n)
    return;

  b.Q[s] = state_formation_rates<MaxNs>(b.T[s], b.P[s], b.Y + s, b.ld, m, th, b.wdot + s, b.ld,
                                        q_out != nullptr ? q_out + s : nullptr, b.ld);
}

// Launches one instance (each has its own stack size, hence its own block).
template <int MaxNs>
void launch_rates(const BatchView& b, const MechanismView& m, const ThermoView& th, double* q_out,
                  cudaStream_t stream) {
  const int block = block_size_for(formation_rates_kernel<MaxNs>, b.n);
  const int grid = (b.n + block - 1) / block;  // one thread per state
  formation_rates_kernel<MaxNs><<<grid, block, 0, stream>>>(b, m, th, q_out);
  CUDA_CHECK(cudaGetLastError());
}

// Picks the smallest compiled MaxNs >= ns: template arguments are fixed at
// compile time, ns is known only at run time.
void formation_rates(const BatchView& b, const MechanismView& m, const ThermoView& th,
                     double* q_out, cudaStream_t stream) {
  if (b.n == 0)
    return;

  if (b.ns <= 32)
    launch_rates<32>(b, m, th, q_out, stream);
  else if (b.ns <= 64)
    launch_rates<64>(b, m, th, q_out, stream);
  else if (b.ns <= 128)
    launch_rates<128>(b, m, th, q_out, stream);
  else if (b.ns <= 256)
    launch_rates<256>(b, m, th, q_out, stream);
  else if (b.ns <= 640)
    launch_rates<640>(b, m, th, q_out, stream);
  else
    throw std::invalid_argument("too many species");
}
