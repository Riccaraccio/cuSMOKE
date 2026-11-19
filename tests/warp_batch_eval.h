#pragma once
// Option A's warp-per-state kernels (WarpBatch, src/WarpBatch.cuh) next to the
// thread-per-state ones (batch_rhs, batch_jacobian, batch_lu_factor,
// batch_lu_solve) on the same states, from host arrays: results for
// test_warp_batch to compare, and times. No CUDA types here, so the host-only
// test that includes OpenSMOKE++ can call it; implemented in warp_batch_eval.cu.
#include "Radiation.h"
#include <vector>

struct MechanismView;
struct ThermoView;
struct SparsePattern;
struct LuScheduleView;

// Every vector state-major, as batch_rhs: [n * (ns+1)] or [n * nnz(J)].
// "_t": thread-per-state kernel, "_w": WarpBatch with the given lanes.
struct WarpEval {
  std::vector<double> f_t, f_w;    // RHS, radiation off
  std::vector<double> fr_t, fr_w;  // RHS with rad (thread: device_batch_reactor_rhs)
  std::vector<double> J_t, J_w;    // J[s*nnz + e]
  std::vector<double> x_t, x_w;    // x = M^{-1} b, M = I - gamma J_t (both factor the same M)
  std::vector<int> ok_t, ok_w;     // pivot flags
  bool in_place_same = false;      // WarpBatch::lu_solve with x = b gives x_w bit for bit
  // The fused setups, I - gamma J assembled in the factor kernel from J_t
  // (WarpBatch::lu_setup, batch_lu_setup), then the same solves: x = M^{-1} b
  // again, and their pivot flags.
  std::vector<double> x_fw, x_ft;
  std::vector<int> ok_fw, ok_ft;
};

// y[n * (ns+1)], P, rho, cp [n] as batch_rhs; b like y. jp: the pattern of J
// (jacobian_pattern(Exact)) and lu its schedule on the device. Throws
// std::invalid_argument if WarpBatch cannot run with these lanes.
WarpEval eval_warp_batch(const MechanismView& m, const ThermoView& th, const SparsePattern& jp,
                         const LuScheduleView& lu, int lanes, const std::vector<double>& y,
                         const std::vector<double>& P, const std::vector<double>& rho,
                         const std::vector<double>& cp, const Radiation& rad, double gamma,
                         const std::vector<double>& b);

// Milliseconds per call, [0] thread-per-state as cvode_batch calls it, [1]
// WarpBatch: rhs (radiation off); jac (thread: batch_jacobian entry-major plus
// entry_to_state_major; warp: straight to state-major); fac (LU factor of M,
// state-major, as CVODE forms it); sol (one solve). Each the mean of reps
// calls after one warm-up call, timed with CUDA events.
struct WarpTimes {
  double rhs[2], jac[2], fac[2], sol[2];
};
WarpTimes time_warp_batch(const MechanismView& m, const ThermoView& th, const SparsePattern& jp,
                          const LuScheduleView& lu, int lanes, const std::vector<double>& y,
                          const std::vector<double>& P, const std::vector<double>& rho,
                          const std::vector<double>& cp, double gamma, int reps);
