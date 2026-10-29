// M3.3, option A: one CVODE over the whole batch (CvodeBatch.h).
//
// SKELETON: the TODOs are yours. The pattern of every SUNDIALS call is in
// tests/test_sundials.cu (the SPGMR branch); guide ch. 16 for the CVODE glue.
#include "CvodeBatch.h"
#include "Reactor.cuh"
#include "cuCommon.cuh"
#include <cvode/cvode.h>
#include <nvector/nvector_cuda.h>
#include <sunlinsol/sunlinsol_spgmr.h>
#include <stdexcept>

namespace {

// What the RHS callback needs, handed to CVODE with CVodeSetUserData.
struct UserData {
  int n;
  const double* P;     // device, [n]
  const double* rho;   // device, [n]
  const double* cp;    // device, [n]
  MechanismView m;
  ThermoView th;
};

// f(t, y) for CVODE.
// TODO(M3.3):
//  - device pointers of y and ydot (N_VGetDeviceArrayPointer_Cuda)
//  - batch_rhs (Reactor.cuh) on the stream the vectors use, or the default
//    stream if you leave NVECTOR_CUDA's default (then no sync is needed: same
//    stream, in order)
//  - return 0 on success, -1 if the launch failed (CVODE stops on < 0)
int rhs(sunrealtype t, N_Vector y, N_Vector ydot, void* user) {
  (void)t;
  (void)y;
  (void)ydot;
  (void)user;
  return -1;
}

}  // namespace

CvodeStats cvode_batch(const MechanismView& m, const ThermoView& th, int n, double dt, double* y,
                       const double* P, const double* rho, const double* cp,
                       const CvodeTolerances& tol) {
  // TODO(M3.3), in order:
  //  1. SUNContext.
  //  2. P, rho, cp to the device; fill a UserData.
  //  3. N_Vector y of n*(ns+1) with N_VNew_Cuda; initial states in (host
  //     array, then N_VCopyToDevice_Cuda).
  //  4. abstol N_Vector of the same length: tol.atol_Y on species, tol.atol_T
  //     on T (per-component atol: CVodeSVtolerances).
  //  5. CVodeCreate(CV_BDF), CVodeInit, tolerances, CVodeSetUserData,
  //     CVodeSetMaxNumSteps (500 is too few: see test_sundials.cu).
  //  6. SUNLinSol_SPGMR, no preconditioner; CVodeSetLinearSolver(cv, ls, nullptr).
  //  7. CVode to dt. Decide: CV_NORMAL with CVodeSetStopTime(dt), or let CVODE
  //     step past dt and interpolate? (the CPU reference stops exactly at dt)
  //  8. States back to y (N_VCopyFromDevice_Cuda), counters into CvodeStats.
  //  9. Free everything, device buffers included. Check every call.
  (void)m, (void)th, (void)n, (void)dt, (void)y, (void)P, (void)rho, (void)cp, (void)tol;
  (void)rhs;
  throw std::logic_error("cvode_batch: M3.3 not implemented yet (src/CvodeBatch.cu)");
}
