#pragma once
// Batch-reactor Newton matrix on the GPU from host arrays (for the tests): uploads
// the states, computes J on the device (batch_jacobian), then runs the device
// LU: assemble M = I - gamma J, factor by the schedule, solve M x = b. No CUDA
// types here, so the host-only test that includes OpenSMOKE++ can call it;
// implemented in lu_eval.cu.
#include <vector>

struct MechanismView;
struct ThermoView;
struct SparsePattern;
struct LuScheduleView;

struct LuEval {
  std::vector<double> J;      // [n * nnz(jp)] J[s*nnz + e], the Jacobian the LU factored
  std::vector<double> lu;     // [n * nnz_lu]  factors, a[s*nnz_lu + p] in lu order
  std::vector<double> x;      // [n * (ns+1)]  x[s*(ns+1) + i], unpermuted (batch_rhs layout)
  std::vector<int> pivot_ok;  // [n] 1 if every pivot of state s is finite and non-zero
};

// y[n * (ns+1)], P, rho, cp [n] as batch_rhs; b[n * (ns+1)] like y. jp: the
// pattern J is computed in (jacobian_pattern(Exact)), lu: the schedule of
// symbolic_lu(jp, perm) on the device. Entries the kernels do not write come
// back as NaN.
LuEval eval_lu(const MechanismView& m, const ThermoView& th, const SparsePattern& jp,
               const LuScheduleView& lu, const std::vector<double>& y, const std::vector<double>& P,
               const std::vector<double>& rho, const std::vector<double>& cp, double gamma,
               const std::vector<double>& b);
