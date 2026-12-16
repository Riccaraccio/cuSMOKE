#pragma once
// Batch-reactor Jacobian on the GPU from host arrays (for the tests): uploads the
// states and the pattern, runs the device Jacobian, downloads it. No CUDA
// types here, so the host-only test that includes OpenSMOKE++ can call it;
// implemented in jacobian_eval.cu.
#include <vector>

struct MechanismView;
struct ThermoView;
struct SparsePattern;

// y[n * (ns+1)] state-major (y[s*(ns+1) + k], T last), as batch_rhs; P, rho,
// cp [n]. Returns J = df/dy of batch_rhs with MW_mix held fixed
// (docs/jacobian.md, "Formulation"), host layout J[s*nnz + e] with e the
// entry of `pattern` (CSR, row = f component, column = y component). Entries
// the kernel does not write come back as NaN. Returns an empty vector while
// the device Jacobian is not wired in.
std::vector<double> eval_jacobian(const MechanismView& m, const ThermoView& th,
                                  const SparsePattern& pattern, const std::vector<double>& y,
                                  const std::vector<double>& P, const std::vector<double>& rho,
                                  const std::vector<double>& cp);
