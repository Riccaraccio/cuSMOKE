#pragma once
// Analytic Jacobian of the constant-pressure batch-reactor RHS on the GPU
// (M3.4): host interface. Formulas: JacobianDevice.cuh. Kernel: Jacobian.cu.
// Design and checks: docs/jacobian.md, "Device Jacobian".
#include <cuda_runtime.h>
#include <cstddef>
#include "MechanismView.cuh"
#include "ThermoView.cuh"

// J = df/dy of batch_rhs (FixedMW: MW_mix held fixed, docs/jacobian.md) for n
// states. Every pointer is on the device:
//   y, P, rho, cp   as batch_rhs (Reactor.cuh): y[s*(ns+1) + k], T last
//   ptr, idx        the pattern of J, CSR over the ns+1 rows, from
//                   jacobian_pattern (JacobianPattern.h); with ThirdBody::Dropped
//                   the third-body columns are dropped
//   J               entry e of state s at J[s*state_stride + e*entry_stride]:
//                   (nnz, 1) state-major, (1, n) or (1, ld) entry-major
// Every entry of the pattern is written. Launches on `stream` and returns
// without synchronizing; n == 0 launches nothing. Throws
// std::invalid_argument if ns > 640.
void batch_jacobian(int n, const double* y, const double* P, const double* rho,
                    const double* cp, const MechanismView& m, const ThermoView& th,
                    const int* ptr, const int* idx, double* J, std::size_t state_stride,
                    std::size_t entry_stride, cudaStream_t stream = 0);

// dst[s*nnz + e] = src[e*ld + s] for n states and nnz entries (ld >= n):
// an entry-major Jacobian (batch_jacobian with strides (1, ld)) into the
// state-major layout CVODE's block SUNMatrix_cuSparse holds. batch_jacobian
// accumulates every reaction's contribution into J, which is several times
// faster entry-major (coalesced) than state-major (docs/profiling.md,
// "Option A kernels"); this copy reads and writes each value once, through
// shared-memory tiles so that both sides are coalesced. Launches on `stream`
// and returns without synchronizing; n == 0 or nnz == 0 launches nothing.
void entry_to_state_major(int n, std::size_t nnz, const double* src, std::size_t ld,
                          double* dst, cudaStream_t stream = 0);
