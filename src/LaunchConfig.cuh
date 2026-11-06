#pragma once
// Launch configuration shared by the thread-per-state kernels (Kinetics.cu,
// the reactor RHS). Nsight findings behind block_size_for: docs/profiling.md.
#include "cuCommon.cuh"
#include <cstddef>
#include <cstdint>  // SIZE_MAX
#include <map>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

namespace launch_detail {

// What block_size_for needs from the occupancy API for one kernel on one
// device. None of it depends on n.
struct KernelOccupancy {
  int sms;                  // SM count
  int b0;                   // block with the most resident threads per SM
  std::vector<int> blocks;  // candidates that keep b0's resident threads per SM,
                            // from b0 down in steps of the warp size
};

// Queries the device: about 25 occupancy and attribute calls.
template <class Kernel>
KernelOccupancy query_occupancy(Kernel kernel, int dev) {
  int sms, warp;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev));

  int min_grid, b0, per_sm0;  // min_grid (grid that fills the GPU once) is not used
  CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&min_grid, &b0, kernel, 0, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm0, kernel, b0, 0));
  const int resident = per_sm0 * b0;  // threads per SM at full occupancy

  KernelOccupancy o{sms, b0, {}};
  for (int block = b0; block >= warp; block -= warp) {
    int per_sm;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, 0));
    if (per_sm * block < resident)
      continue;  // would lower occupancy
    o.blocks.push_back(block);
  }
  return o;
}

// Host arithmetic only: the candidate with the fewest threads on the busiest
// SM for n states; on ties the first, i.e. the largest.
inline int pick_block(const KernelOccupancy& o, std::size_t n) {
  int best = o.b0;
  std::size_t best_load = SIZE_MAX;
  for (const int block : o.blocks) {
    const std::size_t grid = (n + block - 1) / block;
    const std::size_t load = (grid + o.sms - 1) / o.sms * block;  // threads on the busiest SM
    if (load < best_load) {
      best_load = load;
      best = block;
    }
  }
  return best;
}

// The cache behind block_size_for, one entry per (kernel, device), shared by
// every kernel (inline: one instance per program). Keyed by the kernel's
// address, not its type: the MaxNs instances of a kernel template share one
// type but differ in stack size, hence in occupancy.
struct OccupancyCache {
  std::shared_mutex mutex;
  std::map<std::pair<const void*, int>, KernelOccupancy> entries;
};
inline OccupancyCache& occupancy_cache() {
  static OccupancyCache cache;
  return cache;
}

// Safe from several host threads: lookups share the lock, a miss queries the
// device under the exclusive lock, once per entry. std::map nodes don't move,
// so the reference stays valid after the lock is released.
template <class Kernel>
const KernelOccupancy& cached_occupancy(Kernel kernel, int dev) {
  OccupancyCache& cache = occupancy_cache();
  const std::pair<const void*, int> key{reinterpret_cast<const void*>(kernel), dev};
  {
    std::shared_lock<std::shared_mutex> read(cache.mutex);
    const auto it = cache.entries.find(key);
    if (it != cache.entries.end())
      return it->second;
  }
  std::unique_lock<std::shared_mutex> write(cache.mutex);
  auto it = cache.entries.find(key);  // another thread may have filled it meanwhile
  if (it == cache.entries.end())
    it = cache.entries.emplace(key, query_occupancy(kernel, dev)).first;
  return it->second;
}

// block_size_for without the cache: queries the device on every call. For
// tests/test_launch_config.cu, which checks that both agree.
template <class Kernel>
int block_size_uncached(Kernel kernel, std::size_t n) {
  int dev;
  CUDA_CHECK(cudaGetDevice(&dev));
  return pick_block(query_occupancy(kernel, dev), n);
}

}  // namespace launch_detail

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
//
// The occupancy queries depend only on the kernel and the device, so they are
// made once per (kernel, device) and cached: the integrators launch the RHS
// thousands of times per solve. Per call: cudaGetDevice, a lookup, the loop.
template <class Kernel>
int block_size_for(Kernel kernel, std::size_t n) {
  int dev;
  CUDA_CHECK(cudaGetDevice(&dev));
  return launch_detail::pick_block(launch_detail::cached_occupancy(kernel, dev), n);
}
