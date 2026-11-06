// block_size_for (src/LaunchConfig.cuh) caches its occupancy queries per
// (kernel, device). Checks that the cached block equals a fresh, uncached
// computation for several n, on kernel instances that share one function type
// but not their occupancy (the cache must key on the kernel, not its type),
// with the cache first filled from several host threads at once. Also prints
// the host cost per call, cached and uncached.
#include "LaunchConfig.cuh"
#include "cuCommon.cuh"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

// Static shared memory sets the occupancy; every instance has the same type.
template <int Shared>
__global__ void shared_kernel(double* out, int n) {
  __shared__ double buf[Shared];
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  buf[threadIdx.x % Shared] = s;
  __syncthreads();
  if (s < n)
    out[s] = buf[(threadIdx.x + 1) % Shared];
}

// A second kernel type, with a per-thread local array as in the chemistry kernels.
template <int Local>
__global__ void local_kernel(double* out, const int* idx, int n) {
  double a[Local];
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n)
    return;
  for (int k = 0; k < Local; ++k)
    a[k] = s + k;
  out[s] = a[idx[s] % Local];  // dynamic index: a stays in local memory
}

const std::size_t ns[] = {1, 32, 1000, 16384, 65536};

// One entry per kernel instance: its name and the two ways to get its block.
struct Instance {
  const char* name;
  int (*cached)(std::size_t);
  int (*uncached)(std::size_t);
};

template <class Kernel, Kernel K>
Instance instance(const char* name) {
  return {name, [](std::size_t n) { return block_size_for(K, n); },
          [](std::size_t n) { return launch_detail::block_size_uncached(K, n); }};
}

int main() {
  const std::vector<Instance> kernels = {
      instance<decltype(&shared_kernel<1>), &shared_kernel<1>>("shared_kernel<1>"),
      instance<decltype(&shared_kernel<1024>), &shared_kernel<1024>>("shared_kernel<1024>"),
      instance<decltype(&shared_kernel<4096>), &shared_kernel<4096>>("shared_kernel<4096>"),
      instance<decltype(&local_kernel<8>), &local_kernel<8>>("local_kernel<8>"),
      instance<decltype(&local_kernel<640>), &local_kernel<640>>("local_kernel<640>"),
  };
  const std::size_t nk = kernels.size(), nn = sizeof ns / sizeof ns[0];

  // Expected blocks, from the device every time; does not touch the cache.
  std::vector<int> expected(nk * nn);
  for (std::size_t i = 0; i < nk; ++i)
    for (std::size_t j = 0; j < nn; ++j)
      expected[i * nn + j] = kernels[i].uncached(ns[j]);

  // First use from several threads at once: they fill the cache concurrently.
  std::atomic<long> bad{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t)
    threads.emplace_back([&, t] {
      for (int rep = 0; rep < 100; ++rep)
        for (std::size_t i = 0; i < nk; ++i) {
          const std::size_t k = (i + t) % nk;  // threads start on different kernels
          for (std::size_t j = 0; j < nn; ++j)
            bad += kernels[k].cached(ns[j]) != expected[k * nn + j];
        }
    });
  for (auto& th : threads)
    th.join();

  // Then from this thread, cache already filled.
  std::printf("%-22s", "block for n =");
  for (const std::size_t n : ns)
    std::printf(" %7zu", n);
  std::printf("\n");
  for (std::size_t i = 0; i < nk; ++i) {
    std::printf("%-22s", kernels[i].name);
    for (std::size_t j = 0; j < nn; ++j) {
      const int b = kernels[i].cached(ns[j]);
      bad += b != expected[i * nn + j];
      std::printf(" %7d", b);
    }
    std::printf("\n");
  }
  bool distinct = false;  // whether this GPU tells the shared_kernel instances apart
  for (std::size_t j = 0; j < nn; ++j)
    distinct |= expected[0 * nn + j] != expected[2 * nn + j];
  std::printf("shared_kernel instances %s on this GPU\n",
              distinct ? "get different blocks" : "get the same blocks (key check is weak here)");

  // Host cost per call (informational, not checked).
  using clock = std::chrono::steady_clock;
  const int calls = 2000;
  volatile int sink = 0;
  for (int pass = 0; pass < 2; ++pass) {
    const auto t0 = clock::now();
    for (int c = 0; c < calls; ++c)
      sink = pass == 0 ? kernels[4].uncached(16384) : kernels[4].cached(16384);
    const double us = std::chrono::duration<double, std::micro>(clock::now() - t0).count() / calls;
    std::printf("block_size_for %-8s %8.3f us per call (local_kernel<640>, n = 16384)\n",
                pass == 0 ? "uncached" : "cached", us);
  }
  (void)sink;

  if (bad != 0) {
    std::fprintf(stderr, "launch_config: FAILED, %ld cached blocks differ from uncached\n",
                 (long)bad);
    return 1;
  }
  std::printf("launch_config: cached == uncached for %zu kernels x %zu n, 8 threads\n", nk, nn);
  return 0;
}
