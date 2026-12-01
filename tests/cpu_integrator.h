#pragma once
// CPU reference integration of one batch reactor (M3.2): serial CVODE (BDF,
// dense direct solve, CVODE's difference-quotient Jacobian) on reactor_rhs
// (opensmoke_reference.h), the CPU twin of the GPU RHS. One state at a time,
// rho and cp frozen over the interval, as the GPU integrators do, or with
// `variable` those of the state at every RHS call (the sandbox's VARPROP).
// With a CpuRadiation, the optically thin radiation in dT/dt.
//
// With `nonnegative` (the default), CVODE keeps every Y_k >= 0
// (CVodeSetConstraints), as the exact solution does. Without it, BDF
// overshoots a fast-decaying species below 0 and the clamp of the RHS then
// removes its consumption, so the negative value persists and grows, paid by
// other species of the same element (docs/reference.md, "Negative mass
// fractions").
//
// Includes OpenSMOKE++ through opensmoke_reference.h: include it from exactly
// one host-only .cpp per executable (CLAUDE.md). Not thread-safe: one
// CpuIntegrator, with its own OpenSMOKE++ maps, per thread.
#include "batch_dataset.h"
#include "opensmoke_reference.h"
#include <cvode/cvode.h>
#include <nvector/nvector_serial.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

struct IntegrationStats {
  long steps = 0, rhs_evals = 0;  // rhs_evals includes the Jacobian's difference quotients
};

class CpuIntegrator {
public:
  CpuIntegrator(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, OpenSMOKE::KineticsMap_CHEMKIN& kin,
                const Tolerances& tol, bool nonnegative = true, bool variable = false,
                CpuRadiation* rad = nullptr)
      : thermo_(thermo),
        kin_(kin),
        ns_(thermo.NumberOfSpecies()),
        nonnegative_(nonnegative),
        variable_(variable),
        rad_(rad),
        scratch_(ns_) {
    check(SUNContext_Create(SUN_COMM_NULL, &ctx_), "SUNContext_Create");
    y_ = N_VNew_Serial(ns_ + 1, ctx_);
    atol_ = N_VNew_Serial(ns_ + 1, ctx_);
    constraints_ = N_VNew_Serial(ns_ + 1, ctx_);
    A_ = SUNDenseMatrix(ns_ + 1, ns_ + 1, ctx_);
    if (!y_ || !atol_ || !constraints_ || !A_)
      throw std::runtime_error("CpuIntegrator: SUNDIALS allocation failed");
    LS_ = SUNLinSol_Dense(y_, A_, ctx_);
    cv_ = CVodeCreate(CV_BDF, ctx_);
    if (!LS_ || !cv_)
      throw std::runtime_error("CpuIntegrator: SUNDIALS allocation failed");

    double* a = N_VGetArrayPointer(atol_);
    for (int k = 0; k < ns_; ++k)
      a[k] = tol.atol_Y;
    a[ns_] = tol.atol_T;
    N_VConst(0., y_);
    check(CVodeInit(cv_, rhs, 0., y_), "CVodeInit");
    check(CVodeSVtolerances(cv_, tol.rtol, atol_), "CVodeSVtolerances");
    check(CVodeSetUserData(cv_, this), "CVodeSetUserData");
    check(CVodeSetLinearSolver(cv_, LS_, A_), "CVodeSetLinearSolver");
    check(CVodeSetMaxNumSteps(cv_, 1000000), "CVodeSetMaxNumSteps");
    if (nonnegative) {
      double* c = N_VGetArrayPointer(constraints_);  // 1: >= 0, 0: free
      std::fill(c, c + ns_, 1.);
      c[ns_] = 0.;
      check(CVodeSetConstraints(cv_, constraints_), "CVodeSetConstraints");
    }
  }
  ~CpuIntegrator() {
    CVodeFree(&cv_);
    SUNLinSolFree(LS_);
    SUNMatDestroy(A_);
    N_VDestroy(constraints_);
    N_VDestroy(atol_);
    N_VDestroy(y_);
    SUNContext_Free(&ctx_);
  }
  CpuIntegrator(const CpuIntegrator&) = delete;
  CpuIntegrator& operator=(const CpuIntegrator&) = delete;

  // y1 = y(dt) from y(0) = y0 (both (Y_1 .. Y_ns, T); y1 may alias y0), at
  // pressure P [Pa] with rho and cp frozen (ignored when `variable`). Ends exactly at dt (a stop time,
  // no interpolation). Throws if CVODE fails. With `nonnegative`, the Y_k of
  // y0 must be >= 0.
  IntegrationStats integrate(const double* y0, double P, double rho, double cp, double dt,
                             double* y1) {
    P_ = P;
    rho_ = rho;
    cp_ = cp;
    if (nonnegative_ && std::any_of(y0, y0 + ns_, [](double v) { return v < 0.; }))
      throw std::invalid_argument(
          "CpuIntegrator: Y_k < 0 in the initial state (constrained "
          "to Y_k >= 0)");
    double* y = N_VGetArrayPointer(y_);
    std::copy(y0, y0 + ns_ + 1, y);
    check(CVodeReInit(cv_, 0., y_), "CVodeReInit");
    check(CVodeSetStopTime(cv_, dt), "CVodeSetStopTime");  // cleared once reached
    sunrealtype t = 0.;
    const int flag = CVode(cv_, dt, y_, &t, CV_NORMAL);
    if (flag < 0)
      throw std::runtime_error("CVode failed with flag " + std::to_string(flag)
                               + " at t = " + std::to_string(t) + " s");
    std::copy(y, y + ns_ + 1, y1);

    IntegrationStats st;
    long nfe = 0, nfe_ls = 0;
    check(CVodeGetNumSteps(cv_, &st.steps), "CVodeGetNumSteps");
    check(CVodeGetNumRhsEvals(cv_, &nfe), "CVodeGetNumRhsEvals");
    check(CVodeGetNumLinRhsEvals(cv_, &nfe_ls), "CVodeGetNumLinRhsEvals");
    st.rhs_evals = nfe + nfe_ls;
    return st;
  }

private:
  static void check(int flag, const char* what) {
    if (flag != 0)
      throw std::runtime_error(std::string(what) + " failed with " + std::to_string(flag));
  }

  static int rhs(sunrealtype, N_Vector y, N_Vector ydot, void* user) {
    CpuIntegrator& self = *static_cast<CpuIntegrator*>(user);
    reactor_rhs(self.thermo_, self.kin_, self.P_, self.rho_, self.cp_, N_VGetArrayPointer(y),
                N_VGetArrayPointer(ydot), self.scratch_, self.variable_, self.rad_);
    return 0;
  }

  OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo_;
  OpenSMOKE::KineticsMap_CHEMKIN& kin_;
  int ns_;
  bool nonnegative_, variable_;
  CpuRadiation* rad_;  // not owned; nullptr: no radiation
  RhsScratch scratch_;
  double P_ = 0., rho_ = 0., cp_ = 0.;
  SUNContext ctx_ = nullptr;
  N_Vector y_ = nullptr, atol_ = nullptr, constraints_ = nullptr;
  SUNMatrix A_ = nullptr;
  SUNLinearSolver LS_ = nullptr;
  void* cv_ = nullptr;
};
