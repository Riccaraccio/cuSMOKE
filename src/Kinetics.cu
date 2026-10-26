// Rates of progress, formation rates and heat release on the GPU (M1.4-M1.5).
// Interface: Kinetics.cuh. Formulas: KineticsDevice.cuh. Layout: docs/layout.md,
// "Kinetics evaluation".
//
// Thread-per-state (guide ch. 9): thread s evaluates every reaction for state
// s, so all lanes of a warp are on the same reaction at the same time. Table
// reads are warp-uniform, and branches on the reaction family never diverge.
#include "Kinetics.cuh"
#include "KineticsDevice.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <cstdint>   // SIZE_MAX
#include <stdexcept>

// MaxNs sizes the per-thread arrays (local memory, 3 * 8 * MaxNs bytes per
// thread); the loops run to b.ns <= MaxNs. See formation_rates for the sizes.
template <int MaxNs>
__global__ void formation_rates_kernel(BatchView b, MechanismView m, ThermoView th, double* q_out) {
  const std::size_t s = blockIdx.x * blockDim.x + threadIdx.x;

  if (s >= b.n) return;

  b.Q[s] = state_formation_rates<MaxNs>(b.T[s], b.P[s], b.Y + s, b.ld, m, th, b.wdot + s,
                                        b.ld, q_out != nullptr ? q_out + s : nullptr, b.ld);
}

// Block size for n states of one kernel instance, from the occupancy API and
// the SM count, never a hard-coded value (guide ch. 9).
//
// The occupancy API alone returns the block b0 with the most resident threads
// per SM, but ignores how the grid spreads over the SMs. For the 621-species
// instance on sm_75, b0 = 768 is one block per SM: N = 16384 is 22 blocks on
// 16 SMs, and the last 6 run while 10 SMs idle (Nsight: SM active cycles 67%
// of elapsed). Blocks go to SMs whole, so the busiest SM gets ceil(grid/SMs)
// of them. Among the block sizes that keep b0's resident threads per SM, take
// the one that puts the fewest threads on the busiest SM; on ties the largest.
template <class Kernel>
int block_size_for(Kernel kernel, std::size_t n) {
  int dev, sms, warp;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev));

  int min_grid, b0, per_sm0;   // min_grid (grid that fills the GPU once) is not used
  CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&min_grid, &b0, kernel, 0, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm0, kernel, b0, 0));
  const int resident = per_sm0*b0;   // threads per SM at full occupancy

  int best = b0;
  std::size_t best_load = SIZE_MAX;
  for (int block = b0; block >= warp; block -= warp) {
    int per_sm;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, 0));
    if (per_sm*block < resident) continue;   // would lower occupancy
    const std::size_t grid = (n + block - 1)/block;
    const std::size_t load = (grid + sms - 1)/sms*block;   // threads on the busiest SM
    if (load < best_load) { best_load = load; best = block; }
  }
  return best;
}

// Launches one instance (each has its own stack size, hence its own block).
template<int MaxNs>
void launch_rates (const BatchView&b, const MechanismView&m, const ThermoView& th, double* q_out) {
  const int block = block_size_for(formation_rates_kernel<MaxNs>, b.n);
  const int grid = (b.n + block - 1)/block;   // one thread per state
  formation_rates_kernel<MaxNs><<<grid, block>>>(b, m, th, q_out);
  CUDA_CHECK(cudaGetLastError());
}

// Picks the smallest compiled MaxNs >= ns: template arguments are fixed at
// compile time, ns is known only at run time.
void formation_rates (const BatchView& b, const MechanismView& m, const ThermoView& th,
                      double* q_out)
{
  if (b.n == 0)
    return;

  if      (b.ns <=   32) launch_rates<32>(b, m, th, q_out);
  else if (b.ns <=   64) launch_rates<64> (b, m, th, q_out);
  else if (b.ns <=  128) launch_rates<128>(b, m, th, q_out);
  else if (b.ns <=  256) launch_rates<256>(b, m, th, q_out);
  else if (b.ns <=  640) launch_rates<640>(b, m, th, q_out);
  else throw std::invalid_argument("too many species");

}
