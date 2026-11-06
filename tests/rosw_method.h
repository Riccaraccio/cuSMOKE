#pragma once
// M3.6: Rosenbrock-W integration of one state on the CPU, the twin of the
// option C kernel. THE USER'S FILE: the method (tableau, stages, error
// estimate, step-size control) goes here. The harness around it is plumbing:
// rosw_problem.h (what a step may call), test_rosw_order (order of the step
// on a problem with an exact solution), test_rosw_cpu (the reference
// batches). docs/rosenbrock.md.
//
// Until these functions are written they return RoswStatus::NotImplemented,
// and the tests that call them exit with 77, which ctest reports as skipped.
// The signatures are what the two tests call. Change them together with
// tests/test_rosw_order.cpp and tests/test_rosw_cpu.cpp.
#include "rosw_problem.h"

enum class RoswStatus {
  Success,
  NotImplemented,
  SingularMatrix,  // factor() failed: a zero or non-finite pivot
  NonFinite,       // NaN or inf in a stage or in the error estimate
  StepTooSmall,    // h fell below RoswOptions::h_min
  TooManySteps,    // RoswOptions::max_steps reached before t1
};

inline const char* rosw_status_name(RoswStatus s) {
  switch (s) {
    case RoswStatus::Success:
      return "success";
    case RoswStatus::NotImplemented:
      return "not implemented";
    case RoswStatus::SingularMatrix:
      return "singular matrix";
    case RoswStatus::NonFinite:
      return "non-finite value";
    case RoswStatus::StepTooSmall:
      return "step too small";
    case RoswStatus::TooManySteps:
      return "too many steps";
  }
  return "?";
}

struct RoswOptions {
  double rtol = 1e-7;
  const double* atol = nullptr;  // [n] per component (test_rosw_cpu: atol_Y for Y_k, atol_T for T)
  double h0 = 0.;                // first step; 0: the integrator picks one
  double h_min = 0.;             // 0: the integrator's own floor
  double h_max = 0.;             // 0: t1 - t0
  long max_steps = 100000;       // accepted + rejected
};

struct RoswStats {
  RoswStatus status = RoswStatus::NotImplemented;
  long steps = 0;      // accepted steps
  long rejected = 0;   // steps rejected by the error test
  double h_last = 0.;  // last accepted h: a first step for the next call on this state
};

// One step of size h from (t, y), accepted or not: y_new is the step's
// solution, err the difference between it and the embedded solution (the
// local error estimate, before any norm). Evaluates J at (t, y) and factors
// I - gamma h J itself. y, y_new, err: [p.n()]; y_new and err must not alias y.
// test_rosw_order calls it with fixed h to measure the order.
inline RoswStatus rosw_step(RoswProblem& p, double t, const double* y, double h, double* y_new,
                            double* err) {
  // TODO(M3.6): the method.
  (void)p, (void)t, (void)y, (void)h, (void)y_new, (void)err;
  return RoswStatus::NotImplemented;
}

// Integrates y from t0 to t1 in place with adaptive steps and ends exactly at
// t1. Each component's error is measured against rtol |y_k| + atol[k].
inline RoswStats rosw_integrate(RoswProblem& p, double t0, double t1, double* y,
                                const RoswOptions& o) {
  // TODO(M3.6): step-size control around rosw_step (or its own loop).
  (void)p, (void)t0, (void)t1, (void)y, (void)o;
  return RoswStats{};
}
