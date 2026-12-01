#pragma once
// Option C (M3.6): every state of a batch of constant-pressure reactors
// integrated over dt on the GPU with its own step size and error norm, by a
// Rosenbrock-W method on the fixed-pattern sparse LU. The GPU counterpart of
// rosw_integrate (tests/rosw_method.h), state by state. The kernel is the
// user's, in RoswBatch.cu; this header fixes only what tests/test_rosw_batch.cpp
// calls. Change it together with that test. docs/rosenbrock.md, "GPU test".
// rosw_batch_device and RoswWorkspace serve the C API (M4.3, docs/capi.md).
#include "Radiation.h"
#include <cstddef>
#include <memory>
#include <vector>

struct MechanismView;
struct ThermoView;
struct SparsePattern;
struct LuScheduleView;

// Outcome of one state. The values of RoswStatus (tests/rosw_method.h), in
// the same order, as plain ints for a device array.
enum RoswBatchStatus : int {
  rosw_success = 0,
  rosw_not_implemented = 1,
  rosw_singular_matrix = 2,  // every retry of a step hit a zero or non-finite pivot
  rosw_non_finite = 3,       // NaN or inf in a stage or in the error estimate
  rosw_step_too_small = 4,   // h fell below the integrator's floor
  rosw_too_many_steps = 5,   // max_steps reached before dt
};

inline const char* rosw_batch_status_name(int s) {
  switch (s) {
    case rosw_success:
      return "success";
    case rosw_not_implemented:
      return "not implemented";
    case rosw_singular_matrix:
      return "singular matrix";
    case rosw_non_finite:
      return "non-finite value";
    case rosw_step_too_small:
      return "step too small";
    case rosw_too_many_steps:
      return "too many steps";
  }
  return "?";
}

// Tolerances as CvodeTolerances (CvodeBatch.h): rtol |y_i| + atol_i per
// component, atol_Y for every Y_k, atol_T [K] for T, so that options A and C
// compare like for like. The rest as RoswOptions (tests/rosw_method.h).
struct RoswBatchOptions {
  double rtol = 1e-7, atol_Y = 1e-12, atol_T = 1e-6;
  int max_steps = 100000;  // per state, accepted + rejected
  // Accepted steps one J may serve; 1: a fresh J every step. 20 since
  // 2026-11-19 (M3.7, docs/integrator-choice.md): 22% faster on the Fatehi
  // replays, neutral on CRECK 368/621, but 2.4x slower on H2/CO ignition at
  // 16,000 states (bench/README.md, job 652698).
  int jacobian_age = 20;
  // Thread-per-state with jacobian_age > 1: when one state of a warp
  // evaluates its J, the others refresh theirs too (the warp waits for that
  // lane anyway). The CPU twin (rosw_integrate) cannot do this, so
  // test_rosw_batch turns it off to compare with it. docs/rosenbrock.md,
  // "Jacobian reuse".
  bool share_jacobian = true;
  // One warp per state (the lanes share the RHS, J and the LU; a persistent
  // grid draws states from a queue); false: one thread per state, which caps
  // ns at 640. docs/rosenbrock.md, "Warp-per-state".
  bool warp_per_state = true;
  // warp_per_state only: lanes that share one state, 8, 16 or 32 (the whole
  // warp), or 0 to choose by the number of reactions (warp_state::auto_lanes:
  // 8 below 128 reactions, else 32). docs/rosenbrock.md, "Lanes per state".
  int lanes_per_state = 0;
  // rho and cp of the state at every RHS call (the sandbox's VARPROP,
  // docs/layout.md, "Variable rho and cp") instead of the frozen inputs,
  // which are then unused. J keeps the frozen formulas at the rho and cp of
  // the state it is evaluated at (docs/jacobian.md, "Variable rho and cp").
  bool variable_properties = false;
  // The optically thin radiation in dT/dt (src/Radiation.h; default off), as
  // the sandbox's opensmoke_optically_thin. J has no radiation term: a
  // W-method keeps its order without it (docs/rosenbrock.md, "Radiation").
  Radiation radiation;
  double h_min = 0;
  double h_max = 0;
  double h0 = 0;
};

// Per state, [n] each.
struct RoswBatchStats {
  std::vector<int> status;     // RoswBatchStatus
  std::vector<int> steps;      // accepted steps
  std::vector<int> rejected;   // attempts rejected: error test, failed factorization, non-finite
  std::vector<int> jacobians;  // Jacobian evaluations
};

// Advances n reactors over dt, each with its own steps.
//   pattern    host: jacobian_pattern(mt, ThirdBody::Exact), the pattern of J
//   lu         device: LuSchedule(symbolic_lu(pattern, perm)).view()
//   y          host, [n * (ns+1)], state-major, T last (the batch_rhs layout):
//              the initial states in, the states at dt out. A state that
//              fails keeps the last y it accepted.
//   P, rho, cp host, [n]: Pa, kg/m^3, J/(kg K); rho and cp frozen over dt
//              (unless opt.variable_properties)
//   dt_per_state  host, [n], or nullptr: state s integrates over
//              [0, dt_per_state[s]] instead of [0, dt] (cusmoke_batchreactor,
//              each case over its own output interval); each > 0 and finite
// A state's failure is reported in its status, not thrown. Throws
// std::invalid_argument if the sizes of m, pattern and lu disagree or an
// option is out of range (check_radiation for opt.radiation).
RoswBatchStats rosw_batch(const MechanismView& m, const ThermoView& th,
                          const SparsePattern& pattern, const LuScheduleView& lu, int n, double dt,
                          double* y, const double* P, const double* rho, const double* cp,
                          const RoswBatchOptions& opt, const double* dt_per_state = nullptr);

// The device scratch of rosw_batch_device, kept from one call to the next
// (M4.3: no allocation per chemistry step once the workspace has served the
// largest batch): the pattern of J, the per-state stats, J, the LU factors and
// the stages, the warp kernel's tables (WarpStateTables). Buffers only grow,
// by 25% beyond what a call needs. One workspace serves one mechanism: the
// tables are rebuilt if a call passes other views or another pattern. Not
// thread-safe; the device is the one current at each call.
class RoswWorkspace {
public:
  RoswWorkspace();
  ~RoswWorkspace();
  RoswWorkspace(const RoswWorkspace&) = delete;
  RoswWorkspace& operator=(const RoswWorkspace&) = delete;

  std::size_t device_bytes() const;  // device memory held, tables included

  struct Impl;  // RoswBatch.cu
  Impl& impl() { return *impl_; }

private:
  std::unique_ptr<Impl> impl_;
};

// rosw_batch on device arrays, with the scratch of ws. y_d, P_d, rho_d and
// cp_d have rosw_batch's layouts and stay on the device; stats are copied
// back (assigned, [n] each, their capacity reused). dt_d: device, [n], or
// nullptr, as rosw_batch's dt_per_state (not checked here). Launches on the
// default stream and synchronizes before returning. Throws as rosw_batch.
void rosw_batch_device(const MechanismView& m, const ThermoView& th, const SparsePattern& pattern,
                       const LuScheduleView& lu, int n, double dt, double* y_d, const double* P_d,
                       const double* rho_d, const double* cp_d, const RoswBatchOptions& opt,
                       RoswWorkspace& ws, RoswBatchStats& stats, const double* dt_d = nullptr);
