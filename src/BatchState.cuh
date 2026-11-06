#pragma once
// Batched thermochemical states on the GPU (M1.1). Layout: docs/layout.md.
//
// One device allocation holds every per-state array in SoA order. Each block
// below is a "row" of ld doubles (one value per state), so state s of species k
// sits at k*ld + s and a warp of consecutive states reads consecutive addresses:
//
//   [ T | P | Y_0 .. Y_ns-1 | wdot_0 .. wdot_ns-1 | Q ]
//   └─ inputs: 2+ns rows ──┘└──── outputs: ns+1 rows ─┘
//
// Columns n..ld-1 are padding states holding a benign valid state, so kernels
// may compute them without producing inf/NaN. Their results are discarded.

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>
#include <vector>

// Non-owning view of a BatchState's device memory, passed BY VALUE to kernels.
// Plain-old-data: it is copied byte for byte into kernel parameter space, so it
// must never own memory or have constructors/destructors. Valid only while the
// BatchState it came from is alive.
struct BatchView {
  int n;         // number of valid states
  int ld;        // leading dimension (>= n, multiple of 32)
  int ns;        // number of species
  double* T;     // [ld]        temperature [K]
  double* P;     // [ld]        pressure [Pa]
  double* Y;     // [ns * ld]   mass fractions, Y[k*ld + s]
  double* wdot;  // [ns * ld]   output: formation rates, wdot[k*ld + s]
  double* Q;     // [ld]        output: heat release
};
static_assert(std::is_trivially_copyable_v<BatchView>, "BatchView is passed by value to kernels");

// Mass fraction of species k in state s. size_t math: k*ld overflows int at
// CRECK scale.
__device__ inline double& Yat(const BatchView& b, int k, int s) {
  return b.Y[(size_t)k * b.ld + s];
}

// Owns the device buffers for n states of ns species, plus host staging
// buffers that convert between the caller's AoS layout and the device SoA
// layout. Allocates once in the constructor; upload/download reuse the buffers.
// Not copyable: it owns a device pointer.
class BatchState {
public:
  // Throws std::invalid_argument if n <= 0 or ns <= 0.
  BatchState(int n, int ns);
  ~BatchState();
  BatchState(const BatchState&) = delete;
  BatchState& operator=(const BatchState&) = delete;

  // Device pointers and sizes for a kernel launch. Take a fresh one per launch.
  BatchView view() const;

  // Host -> device. T[n], P[n], Y_aos[n*ns] with Y_aos[s*ns + k].
  // Packs into SoA on the host, then one cudaMemcpy of [T | P | Y].
  void upload(const double* T, const double* P, const double* Y_aos);

  // Device -> host. wdot_aos[n*ns] with wdot_aos[s*ns + k], Q[n].
  // One cudaMemcpy of [wdot | Q], then unpacks the n real states only.
  void download(double* wdot_aos, double* Q);

private:
  int n_;
  int ns_;
  int ld_;
  double* d_base_ = nullptr;   // the single device allocation; the pointers below point into it
  double* T_;                  // [ld]
  double* P_;                  // [ld]
  double* Y_;                  // [ns * ld]   Y[k*ld + s]
  double* wdot_;               // [ns * ld]   output
  double* Q_;                  // [ld]        output
  std::vector<double> h_in_;   // host staging for [T | P | Y], device layout, padding prefilled
  std::vector<double> h_out_;  // host staging for [wdot | Q], device layout
};
