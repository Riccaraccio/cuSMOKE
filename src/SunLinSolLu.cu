// SUNLinearSolver on the fixed-pattern sparse LU (SunLinSolLu.h).
//
// The contract (sundials_linearsolver.h, CVODE's cvode_ls.c):
//   setup(S, A)          A holds M = I - gamma J (CVODE formed it), or J with
//                        gamma at *gamma (the fused setup). Return 0,
//                        a positive SUNLS_* code for a recoverable failure
//                        (CVODE retries with a smaller step), or a negative
//                        one for an unrecoverable failure.
//   solve(S, A, x, b, t) x = M^{-1} b with the factors of the last setup. A
//                        and the tolerance t are not needed by a direct solver.
#include "SunLinSolLu.h"
#include "LUFactor.cuh"
#include "LuScheduleView.cuh"
#include "WarpBatch.cuh"
#include "cuCommon.cuh"
#include <cuda_runtime.h>
#include <nvector/nvector_cuda.h>
#include <sundials/sundials_errors.h>
#include <sunmatrix/sunmatrix_cusparse.h>
#include <new>
#include <vector>

namespace {

// What the solver keeps between calls.
struct LuContent {
  int n;              // states
  LuScheduleView lu;  // the schedule, on the device
  const WarpBatch* warp;  // nullptr: thread-per-state kernels
  double* a;          // device, [n * lu.nnz_lu]: factors; thread kernels entry-major
                      // (position p of state s at a[p*n + s]: a warp's 32 states share
                      // each sector), WarpBatch state-major (a[s*nnz_lu + p])
  double* pinv;       // device, [n * lu.n], WarpBatch only: 1/u_ii, state-major
  int* pivot_ok;      // device, [n]: per-state pivot flag of the last setup
  const double* gamma;  // host; nullptr: A holds M; else A holds J, gamma here
  sunindextype last_flag;
  std::vector<int> ok_host;  // [n] host copy of pivot_ok
};

LuContent* content(SUNLinearSolver S) {
  return static_cast<LuContent*>(S->content);
}

SUNLinearSolver_Type lu_gettype(SUNLinearSolver) {
  return SUNLINEARSOLVER_DIRECT;
}

SUNLinearSolver_ID lu_getid(SUNLinearSolver) {
  return SUNLINEARSOLVER_CUSTOM;
}

SUNErrCode lu_initialize(SUNLinearSolver S) {
  content(S)->last_flag = SUN_SUCCESS;
  return SUN_SUCCESS;
}

// Factor M = I - gamma J, which CVODE has formed in A, or which the kernel
// assembles from J in A and *gamma (fused setup): block s (state s) holds the
// nnz values of its matrix in the Jacobian pattern's order, contiguous.
// The pivot flags come back to the host (n ints, a synchronizing copy): setup
// runs once per Jacobian or gamma update, not per Newton iteration.
int lu_setup(SUNLinearSolver S, SUNMatrix A) {
  LuContent* c = content(S);
  const double* M = SUNMatrix_cuSparse_Data(A);
  const std::size_t nnz = SUNMatrix_cuSparse_BlockNNZ(A);

  if (c->gamma != nullptr) {
    if (c->warp != nullptr)
      c->warp->lu_setup(c->n, *c->gamma, M, c->a, c->pinv, c->pivot_ok);
    else
      batch_lu_setup(c->n, c->lu, *c->gamma, M, nnz, 1, c->a, 1, c->n, c->pivot_ok);
  } else if (c->warp != nullptr)
    c->warp->lu_factor(c->n, M, c->a, c->pinv, c->pivot_ok);
  else
    batch_lu_factor(c->n, c->lu, M, nnz, 1, c->a, 1, c->n, c->pivot_ok);
  if (cudaMemcpy(c->ok_host.data(), c->pivot_ok, c->n * sizeof(int), cudaMemcpyDeviceToHost)
      != cudaSuccess) {
    c->last_flag = SUN_ERR_EXT_FAIL;
    return SUN_ERR_EXT_FAIL;  // unrecoverable
  }
  for (int s = 0; s < c->n; ++s)
    if (c->ok_host[s] == 0) {
      c->last_flag = SUNLS_LUFACT_FAIL;
      return SUNLS_LUFACT_FAIL;  // recoverable: CVODE retries with a smaller step
    }
  c->last_flag = SUN_SUCCESS;
  return SUN_SUCCESS;
}

// x = M^{-1} b with the factors of the last setup. x and b are in the
// batch_rhs layout, as batch_lu_solve expects. Launched on the default
// stream, the N_Vectors' stream in cvode_batch, so CVODE's next vector
// operation runs after it without a synchronization.
int lu_solve(SUNLinearSolver S, SUNMatrix, N_Vector x, N_Vector b, sunrealtype) {
  LuContent* c = content(S);
  if (c->warp != nullptr)
    c->warp->lu_solve(c->n, c->a, c->pinv, N_VGetDeviceArrayPointer_Cuda(b),
                      N_VGetDeviceArrayPointer_Cuda(x));
  else
    batch_lu_solve(c->n, c->lu, c->a, 1, c->n, N_VGetDeviceArrayPointer_Cuda(b),
                   N_VGetDeviceArrayPointer_Cuda(x));
  c->last_flag = SUN_SUCCESS;
  return SUN_SUCCESS;
}

sunindextype lu_lastflag(SUNLinearSolver S) {
  return content(S)->last_flag;
}

SUNErrCode lu_free(SUNLinearSolver S) {
  if (S == nullptr)
    return SUN_SUCCESS;
  if (S->content != nullptr) {
    LuContent* c = content(S);
    cuda_free_noexit(c->a);
    cuda_free_noexit(c->pinv);
    cuda_free_noexit(c->pivot_ok);
    delete c;
    S->content = nullptr;
  }
  SUNLinSolFreeEmpty(S);
  return SUN_SUCCESS;
}

}  // namespace

SUNLinearSolver SUNLinSol_cuSmokeLU(int n, const LuScheduleView& lu, SUNContext ctx,
                                    const WarpBatch* warp, const double* gamma) {
  SUNLinearSolver S = SUNLinSolNewEmpty(ctx);
  if (S == nullptr)
    return nullptr;

  S->ops->gettype = lu_gettype;
  S->ops->getid = lu_getid;
  S->ops->initialize = lu_initialize;
  S->ops->setup = lu_setup;
  S->ops->solve = lu_solve;
  S->ops->lastflag = lu_lastflag;
  S->ops->free = lu_free;

  LuContent* c =
      new (std::nothrow) LuContent{n, lu, warp, nullptr, nullptr, nullptr, gamma, SUN_SUCCESS, {}};
  if (c == nullptr) {
    SUNLinSolFreeEmpty(S);
    return nullptr;
  }
  c->ok_host.resize(n);
  S->content = c;
  if (cudaMalloc(&c->a, static_cast<std::size_t>(n) * lu.nnz_lu * sizeof(double)) != cudaSuccess
      || cudaMalloc(&c->pivot_ok, static_cast<std::size_t>(n) * sizeof(int)) != cudaSuccess
      || (warp != nullptr
          && cudaMalloc(&c->pinv, static_cast<std::size_t>(n) * lu.n * sizeof(double))
                 != cudaSuccess)) {
    lu_free(S);
    return nullptr;
  }
  return S;
}
