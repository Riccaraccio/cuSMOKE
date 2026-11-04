#pragma once
// Batched fixed-pattern sparse LU of the Newton matrix M = I - gamma J on the
// GPU (M3.5): host interface. Per-state functions: LUFactorDevice.cuh.
// Kernels: LUFactor.cu. Design and checks: docs/jacobian.md.
//
// The linear solver of a batch integrator (option A's SUNLinearSolver): setup
// once per new M, solve once per Newton iteration. A per-state integrator
// (option C) calls the device functions inside its own kernel instead.
#include <cuda_runtime.h>
#include <cstddef>
#include "LuScheduleView.cuh"

// Assemble and factor M = I - gamma J for n states. Every pointer is on the
// device:
//   J          the Jacobian (batch_jacobian), entry e of state s at
//              J[s*j_state + e*j_entry]
//   a          the factors, position p of state s at a[s*a_state + p*a_entry]
//              ([n * lu.nnz_lu] doubles)
//   pivot_ok   optional (nullptr to skip), [n]: 1 if every pivot of state s is
//              finite and non-zero, else 0 (no pivoting: reject the step)
// State-major is (nnz, 1), entry-major (1, n). Launches on `stream` and
// returns without synchronizing; n == 0 launches nothing.
void batch_lu_setup(int n, const LuScheduleView& lu, double gamma, const double* J,
                    std::size_t j_state, std::size_t j_entry, double* a, std::size_t a_state,
                    std::size_t a_entry, int* pivot_ok = nullptr, cudaStream_t stream = 0);

// The same from M = I - gamma J already assembled in the Jacobian pattern
// (entry e of state s at M[s*m_state + e*m_entry]): scatter into lu order
// and factor. For a caller that forms M itself, as CVODE does in a
// SUNMatrix_cuSparse ((nnz, 1), state-major).
void batch_lu_factor(int n, const LuScheduleView& lu, const double* M, std::size_t m_state,
                     std::size_t m_entry, double* a, std::size_t a_state, std::size_t a_entry,
                     int* pivot_ok = nullptr, cudaStream_t stream = 0);

// x = M^{-1} b for n states with the factors of batch_lu_setup or batch_lu_factor. b and x in the
// batch_rhs layout: component i of state s at [s*lu.n + i]. x may be b.
// Throws std::invalid_argument if lu.n > 641 (ns > 640), the largest compiled
// size of the per-thread work array.
void batch_lu_solve(int n, const LuScheduleView& lu, const double* a, std::size_t a_state,
                    std::size_t a_entry, const double* b, double* x, cudaStream_t stream = 0);
