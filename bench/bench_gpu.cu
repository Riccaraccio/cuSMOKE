// GPU side of bench_gpu.h.
#include "bench_gpu.h"
#include "BatchState.cuh"
#include "Kinetics.cuh"
#include "cuCommon.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>

namespace {

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t h = v.size() / 2;
  return (v.size() % 2) ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

double minimum(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }

}  // namespace

GpuTiming time_gpu(const MechanismView& m, const ThermoView& th, const std::vector<double>& T,
                   const std::vector<double>& P, const std::vector<double>& Y, int reps,
                   std::vector<double>& wdot) {
  using clock = std::chrono::steady_clock;
  const int n = static_cast<int>(T.size());
  GpuTiming t;
  if (n == 0 || reps <= 0)
    return t;

  BatchState bs(n, m.ns);
  std::vector<double> Q(n);
  wdot.resize(static_cast<std::size_t>(n) * m.ns);

  auto end_to_end = [&]() {
    bs.upload(T.data(), P.data(), Y.data());
    formation_rates(bs.view(), m, th);
    bs.download(wdot.data(), Q.data());   // synchronous: waits for the kernel
  };
  end_to_end();   // warm-up: first launch of each kernel instance loads it

  std::vector<double> e2e, kernel;
  for (int i = 0; i < reps; ++i) {
    const auto t0 = clock::now();
    end_to_end();
    e2e.push_back(std::chrono::duration<double, std::milli>(clock::now() - t0).count());
  }

  // The states uploaded by the last end-to-end call are still on the device.
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  for (int i = 0; i < reps; ++i) {
    CUDA_CHECK(cudaEventRecord(start));
    formation_rates(bs.view(), m, th);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    kernel.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  t.kernel_ms = median(kernel);
  t.kernel_min_ms = minimum(kernel);
  t.e2e_ms = median(e2e);
  t.e2e_min_ms = minimum(e2e);
  return t;
}

std::string gpu_description() {
  int dev = 0, runtime = 0, driver = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  char buf[512];
  std::snprintf(buf, sizeof buf, "%s, sm_%d%d, %d SMs, CUDA runtime %d.%d / driver %d.%d", p.name,
                p.major, p.minor, p.multiProcessorCount, runtime / 1000, (runtime % 1000) / 10,
                driver / 1000, (driver % 1000) / 10);
  return buf;
}
