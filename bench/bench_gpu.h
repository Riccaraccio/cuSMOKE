#pragma once
// GPU side of the kinetics benchmark (bench_kinetics.cpp): times formation_rates
// on one batch. No CUDA types here, so the translation unit that includes
// OpenSMOKE++ can call it; implemented in bench_gpu.cu.

#include <string>
#include <vector>

struct MechanismView;
struct ThermoView;

// Milliseconds, median and minimum over the timed repetitions.
struct GpuTiming {
  double kernel_ms = 0., kernel_min_ms = 0.;  // formation_rates alone, data already on the GPU
  double e2e_ms = 0., e2e_min_ms = 0.;        // upload + formation_rates + download
};

// n = T.size() states, Y state-major [n * ns]. The BatchState is allocated once,
// outside the timing, as a solver would keep it between calls. One untimed
// warm-up call, then `reps` timed calls of each kind:
//   kernel: cudaEvents around formation_rates (includes its host-side launch
//           work: the occupancy query and the launch itself);
//   e2e:    wall clock around upload (AoS->SoA repack + copy), formation_rates
//           and download (copy + SoA->AoS repack), what a caller pays per call.
// wdot (state-major [n * ns]) is filled from the last end-to-end call.
GpuTiming time_gpu(const MechanismView& m, const ThermoView& th, const std::vector<double>& T,
                   const std::vector<double>& P, const std::vector<double>& Y, int reps,
                   std::vector<double>& wdot);

// "<name>, sm_XY, <SMs> SMs, CUDA runtime A.B / driver C.D" of the current device.
std::string gpu_description();
