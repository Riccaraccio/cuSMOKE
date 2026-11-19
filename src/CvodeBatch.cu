// M3.3, option A: one CVODE over the whole batch (CvodeBatch.h).
//
// The pattern of every SUNDIALS call is in tests/test_sundials.cu (the SPGMR
// branch); guide ch. 16 for the CVODE glue. M3.5 adds the direct sparse LU
// (CvodeDirectLu): a block-CSR SUNMatrix (as test_sundials.cu's direct
// branch), batch_jacobian as CVODE's Jacobian function, and the solver of
// SunLinSolLu.h. With CvodeDirectLu::lanes > 0 (the default) the RHS, J and
// the LU run on WarpBatch's warp-per-state kernels (WarpBatch.cuh; wired in at
// the user's request, 2026-11-18).
#include "CvodeBatch.h"
#include "Jacobian.cuh"
#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "Reactor.cuh"
#include "SunLinSolLu.h"
#include "WarpBatch.cuh"
#include "cuCommon.cuh"
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cvode/cvode.h>
#include <memory>
#include <nvector/nvector_cuda.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_linearsolver.h>
#include <sunlinsol/sunlinsol_spgmr.h>
#include <sunmatrix/sunmatrix_cusparse.h>
#include <stdexcept>
#include <string>
#include <vector>

// SUNDIALS functions return 0 on success. Throws, as CvodeBatch.h promises.
#define SUN_CHECK(call)                                                                           \
  do {                                                                                            \
    const int r_ = (call);                                                                        \
    if (r_ != 0)                                                                                  \
      throw std::runtime_error(std::string(#call) + " failed with " + std::to_string(r_) + " at " \
                               + __FILE__ + ":" + std::to_string(__LINE__));                      \
  } while (0)

namespace {

// SUNDIALS constructors return nullptr on failure.
template <class T>
T not_null(T p, const char* what) {
  if (!p)
    throw std::runtime_error(std::string(what) + " returned nullptr");
  return p;
}

// What the RHS callback needs, handed to CVODE with CVodeSetUserData.
struct UserData {
  int n;
  const double* P;    // device, [n]
  const double* rho;  // device, [n]
  const double* cp;   // device, [n]
  MechanismView m;
  ThermoView th;
  double* J_entry = nullptr;  // device, [nnz * n], direct LU, thread kernels only: J entry-major
  const WarpBatch* warp = nullptr;  // direct LU with lanes > 0: the warp-per-state kernels
  double gamma = 0.;  // fused setup: gamma of the last linear system, for SUNLinSol_cuSmokeLU
  long jac_evals = 0;  // fused setup: Jacobian evaluations (CVODE counts only its own linsys's)
};

// f(t, y) for CVODE.
int rhs(sunrealtype t, N_Vector y, N_Vector ydot, void* user) {
  //  - device pointers of y and ydot (N_VGetDeviceArrayPointer_Cuda)
  double* ydot_d = N_VGetDeviceArrayPointer_Cuda(ydot);
  double* y_d = N_VGetDeviceArrayPointer_Cuda(y);
  UserData* ud = (UserData*)user;

  //  - batch_rhs (Reactor.cuh) on the default stream, which NVECTOR_CUDA's
  //    vectors use too (no sync is needed: same stream, in order)
  if (ud->warp != nullptr)
    ud->warp->rhs(t, ud->n, y_d, ydot_d, ud->P, ud->rho, ud->cp);
  else
    batch_rhs(t, ud->n, y_d, ydot_d, ud->P, ud->rho, ud->cp, ud->m, ud->th);

  return 0;
}

// J(t, y) for CVODE (direct LU only), into the block-CSR SUNMatrix Jac: block s
// holds state s's Jacobian in the pattern's order (strides (nnz, 1)); the
// pattern of one block, shared by all, is on the device in the matrix. CVODE
// keeps a copy and forms M = I - gamma J from it. batch_jacobian writes J
// entry-major into ud->J_entry, several times faster than straight into the
// state-major matrix (docs/profiling.md, "Option A kernels"), and
// entry_to_state_major copies it over. WarpBatch writes it state-major
// directly, in the same pattern.
int jac(sunrealtype, N_Vector y, N_Vector, SUNMatrix Jac, void* user, N_Vector, N_Vector,
        N_Vector) {
  const UserData* ud = static_cast<const UserData*>(user);
  if (ud->warp != nullptr) {
    ud->warp->jacobian(ud->n, N_VGetDeviceArrayPointer_Cuda(y), ud->P, ud->rho, ud->cp,
                       SUNMatrix_cuSparse_Data(Jac));
    return 0;
  }
  const std::size_t nnz = SUNMatrix_cuSparse_BlockNNZ(Jac);
  batch_jacobian(ud->n, N_VGetDeviceArrayPointer_Cuda(y), ud->P, ud->rho, ud->cp, ud->m, ud->th,
                 SUNMatrix_cuSparse_IndexPointers(Jac), SUNMatrix_cuSparse_IndexValues(Jac),
                 ud->J_entry, 1, ud->n);
  entry_to_state_major(ud->n, nnz, ud->J_entry, ud->n, SUNMatrix_cuSparse_Data(Jac));
  return 0;
}

// The linear system for CVODE (direct LU, fused setup), in place of CVODE's
// default (cvLsLinSys in cvode_ls.c), which copies J into a saved matrix,
// copies it back when J is reused and forms M = I - gamma J in A with
// SUNMatScaleAddI. Here A holds J from one evaluation to the next (nothing
// else writes it: the direct solver ignores A in solve), and gamma goes to
// SUNLinSol_cuSmokeLU through UserData, whose setup assembles M inside the
// factor kernel. jok: J may be reused; jcur: whether J was evaluated.
int linsys(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix A, sunbooleantype jok,
           sunbooleantype* jcur, sunrealtype gamma, void* user, N_Vector t1, N_Vector t2,
           N_Vector t3) {
  UserData* ud = static_cast<UserData*>(user);
  ud->gamma = gamma;
  if (jok) {
    *jcur = SUNFALSE;
    return 0;
  }
  *jcur = SUNTRUE;
  ++ud->jac_evals;
  return jac(t, y, fy, A, user, t1, t2, t3);
}

}  // namespace

CvodeStats cvode_batch(const MechanismView& m, const ThermoView& th, int n, double dt, double* y,
                       const double* P, const double* rho, const double* cp,
                       const CvodeTolerances& tol, const CvodeDirectLu* direct) {
  const int len = n * (m.ns + 1);

  //  1. SUNContext.
  SUNContext ctx;
  SUN_CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx));

  //  2. P, rho, cp to the device; fill a UserData.
  double *P_d, *rho_d, *cp_d;
  CUDA_CHECK(cudaMalloc(&P_d, sizeof(double) * n));
  CUDA_CHECK(cudaMalloc(&rho_d, sizeof(double) * n));
  CUDA_CHECK(cudaMalloc(&cp_d, sizeof(double) * n));

  CUDA_CHECK(cudaMemcpy(P_d, P, sizeof(double) * n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rho_d, rho, sizeof(double) * n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(cp_d, cp, sizeof(double) * n, cudaMemcpyHostToDevice));

  UserData ud;
  ud.n = n;
  ud.P = P_d;
  ud.rho = rho_d;
  ud.cp = cp_d;
  ud.m = m;
  ud.th = th;

  //  3. N_Vector y of n*(ns+1) with N_VNew_Cuda; initial states in (host
  //     array, then N_VCopyToDevice_Cuda).
  N_Vector y_d = not_null(N_VNew_Cuda(len, ctx), "N_VNew_Cuda");
  double* yh = N_VGetHostArrayPointer_Cuda(y_d);
  std::copy(y, y + len, yh);
  N_VCopyToDevice_Cuda(y_d);
  SUN_CHECK(N_VEnableFusedOps_Cuda(y_d, SUNTRUE));

  //  4. abstol N_Vector of the same length: tol.atol_Y on species, tol.atol_T
  //     on T (per-component atol: CVodeSVtolerances).
  N_Vector atol = not_null(N_VNew_Cuda(len, ctx), "N_VNew_Cuda");
  double* atolh = N_VGetHostArrayPointer_Cuda(atol);
  for (int i = 0; i < len; i++) {
    if (i % (m.ns + 1) == m.ns) {
      atolh[i] = tol.atol_T;
    } else {
      atolh[i] = tol.atol_Y;
    }
  }
  N_VCopyToDevice_Cuda(atol);

  // Constraint vector, as the CPU reference (tests/cpu_integrator.h): 1 (>= 0)
  // on every Y_k, 0 (free) on T.
  N_Vector constraints = nullptr;
  if (tol.nonnegative) {
    constraints = not_null(N_VNew_Cuda(len, ctx), "N_VNew_Cuda");
    double* ch = N_VGetHostArrayPointer_Cuda(constraints);
    for (int i = 0; i < len; i++)
      ch[i] = (i % (m.ns + 1) == m.ns) ? 0. : 1.;
    N_VCopyToDevice_Cuda(constraints);
  }

  //  5. CVodeCreate(CV_BDF), CVodeInit, tolerances, CVodeSetUserData,
  //     CVodeSetMaxNumSteps (500 is too few: see test_sundials.cu).
  void* cv = not_null(CVodeCreate(CV_BDF, ctx), "CVodeCreate");
  SUN_CHECK(CVodeInit(cv, rhs, 0, y_d));
  SUN_CHECK(CVodeSetUserData(cv, &ud));
  SUN_CHECK(CVodeSetMaxNumSteps(cv, 100000));
  SUN_CHECK(CVodeSVtolerances(cv, tol.rtol, atol));
  if (constraints != nullptr)
    SUN_CHECK(CVodeSetConstraints(cv, constraints));

  //  6. Linear solver.
  SUNLinearSolver ls = nullptr;
  SUNMatrix A = nullptr;            // direct LU only
  cusparseHandle_t cusp = nullptr;  // direct LU only
  std::unique_ptr<WarpBatch> warp;  // direct LU with lanes > 0
  if (direct == nullptr) {
    // SUNLinSol_SPGMR, no preconditioner; CVodeSetLinearSolver(cv, ls, nullptr).
    ls = not_null(SUNLinSol_SPGMR(y_d, SUN_PREC_NONE, 0, ctx), "SUNLinSol_SPGMR");
    SUN_CHECK(CVodeSetLinearSolver(cv, ls, nullptr));
    SUN_CHECK(SUNLinSol_SPGMRSetGSType(ls, SUN_CLASSICAL_GS));
  } else {
    // The direct sparse LU: J in a block-diagonal SUNMatrix_cuSparse (one block
    // per state, the Jacobian pattern shared by all), M = I - gamma J formed by
    // CVODE, factored and solved by SUNLinSol_cuSmokeLU (SunLinSolLu.h).
    if (cusparseCreate(&cusp) != CUSPARSE_STATUS_SUCCESS)
      throw std::runtime_error("cusparseCreate failed");
    const SparsePattern& pat = *direct->pattern;
    A = not_null(SUNMatrix_cuSparse_NewBlockCSR(n, m.ns + 1, m.ns + 1, pat.nnz(), cusp, ctx),
                 "SUNMatrix_cuSparse_NewBlockCSR");
    SUN_CHECK(SUNMatrix_cuSparse_SetFixedPattern(A, SUNTRUE));
    std::vector<int> ptr = pat.ptr, idx = pat.idx;  // CopyToDevice takes non-const int*
    SUN_CHECK(SUNMatrix_cuSparse_CopyToDevice(A, nullptr, ptr.data(), idx.data()));
    if (direct->lanes != 0) {
      warp = std::make_unique<WarpBatch>(m, th, pat, *direct->lu, direct->lanes);
      ud.warp = warp.get();
    } else {
      CUDA_CHECK(cudaMalloc(&ud.J_entry, sizeof(double) * pat.nnz() * n));
    }
    ls = not_null(SUNLinSol_cuSmokeLU(n, *direct->lu, ctx, ud.warp,
                                      direct->fused_setup ? &ud.gamma : nullptr),
                  "SUNLinSol_cuSmokeLU");
    SUN_CHECK(CVodeSetLinearSolver(cv, ls, A));
    SUN_CHECK(CVodeSetJacFn(cv, jac));
    if (direct->fused_setup)
      SUN_CHECK(CVodeSetLinSysFn(cv, linsys));
  }
  // When to redo the setup (a new factorization with the direct LU); 0 keeps
  // CVODE's defaults (CvodeTolerances).
  if (tol.dgmax_lsetup > 0.)
    SUN_CHECK(CVodeSetDeltaGammaMaxLSetup(cv, tol.dgmax_lsetup));
  if (tol.lsetup_frequency > 0)
    SUN_CHECK(CVodeSetLSetupFrequency(cv, tol.lsetup_frequency));

  //  7. CVode to dt, stopping exactly on it (CVodeSetStopTime) as the CPU
  //     reference does, instead of stepping past dt and interpolating.
  SUN_CHECK(CVodeSetStopTime(cv, dt));
  sunrealtype t;
  int status = CVode(cv, dt, y_d, &t, CV_NORMAL);
  if (status < 0)
    throw std::runtime_error("CVode failed with flag " + std::to_string(status)
                             + " at t = " + std::to_string(t) + " s");

  //  8. States back to y (N_VCopyFromDevice_Cuda), counters into CvodeStats.
  N_VCopyFromDevice_Cuda(y_d);
  std::copy(yh, yh + len, y);

  CvodeStats stats;
  SUN_CHECK(CVodeGetNumLinRhsEvals(cv, &stats.lin_rhs_evals));
  SUN_CHECK(CVodeGetNumRhsEvals(cv, &stats.rhs_evals));
  SUN_CHECK(CVodeGetNumSteps(cv, &stats.steps));
  SUN_CHECK(CVodeGetNumErrTestFails(cv, &stats.error_test_fails));
  SUN_CHECK(CVodeGetNumNonlinSolvIters(cv, &stats.newton_iters));
  SUN_CHECK(CVodeGetNumNonlinSolvConvFails(cv, &stats.newton_fails));
  SUN_CHECK(CVodeGetNumLinIters(cv, &stats.linear_iters));
  SUN_CHECK(CVodeGetNumLinConvFails(cv, &stats.linear_fails));
  SUN_CHECK(CVodeGetNumJacEvals(cv, &stats.jac_evals));
  if (direct != nullptr && direct->fused_setup)
    stats.jac_evals = ud.jac_evals;
  SUN_CHECK(CVodeGetNumLinSolvSetups(cv, &stats.lin_setups));
  SUN_CHECK(CVodeGetNumConstraintFails(cv, &stats.constraint_fails));
  SUN_CHECK(CVodeGetNumConstraintCorrections(cv, &stats.constraint_corrections));

  //  9. Free everything, device buffers included. Check every call.
  CVodeFree(&cv);
  SUN_CHECK(SUNLinSolFree(ls));
  if (A != nullptr)
    SUNMatDestroy(A);
  if (cusp != nullptr)
    cusparseDestroy(cusp);
  N_VDestroy(y_d);
  N_VDestroy(atol);
  if (constraints != nullptr)
    N_VDestroy(constraints);
  SUN_CHECK(SUNContext_Free(&ctx));

  CUDA_CHECK(cudaFree(P_d));
  CUDA_CHECK(cudaFree(rho_d));
  CUDA_CHECK(cudaFree(cp_d));
  if (ud.J_entry != nullptr)
    CUDA_CHECK(cudaFree(ud.J_entry));

  return stats;
}
