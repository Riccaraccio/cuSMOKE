#pragma once
// Launch configuration shared by the thread-per-state kernels (Kinetics.cu,
// the reactor RHS). Nsight findings behind block_size_for: docs/profiling.md.
#include "cuCommon.cuh"
#include <cstddef>
#include <cstdint>   // SIZE_MAX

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
