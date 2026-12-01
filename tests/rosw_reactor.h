#pragma once
// M3.6 plumbing: one constant-pressure batch reactor as a RoswProblem
// (rosw_problem.h), on the CPU twin of the GPU RHS (reactor_rhs,
// opensmoke_reference.h), with rho and cp frozen over the interval as
// batch_rhs, or those of the state at each call (set_properties, the
// sandbox's VARPROP), and with or without the optically thin radiation
// (set_radiation). docs/rosenbrock.md, "Reactor test".
//
// The Jacobian is a central finite difference (fd_jacobian.h, 2n RHS
// evaluations, not counted in RoswCounters::rhs), in one of three versions:
//   FixedMW  of the FixedMW formulation, on jacobian_pattern(Exact): the
//            Jacobian the GPU kernel gets from batch_jacobian, up to the
//            difference error (test_jacobian checks the two agree).
//   Dropped  the same values on jacobian_pattern(Dropped): third-body
//            efficiencies left out, a sparser and less exact J.
//   Full     of reactor_rhs itself, dense: the exact Jacobian of the RHS,
//            with the rank-one term through MW_mix.
// FixedMW and Dropped are approximations: a W-method keeps its order with
// them, a classical Rosenbrock method does not.
//
// Includes OpenSMOKE++ through fd_jacobian.h: include it from exactly one
// host-only .cpp per executable (CLAUDE.md). One ReactorProblem, with its own
// OpenSMOKE++ maps, per thread.
#include "fd_jacobian.h"
#include "rosw_problem.h"
#include <cstdint>
#include <random>
#include <string>
#include <vector>

enum class RoswJacobian { FixedMW, Dropped, Full };

inline const char* rosw_jacobian_name(RoswJacobian j) {
  switch (j) {
    case RoswJacobian::FixedMW:
      return "fixedmw";
    case RoswJacobian::Dropped:
      return "dropped";
    case RoswJacobian::Full:
      return "full";
  }
  return "?";
}

inline bool parse_rosw_jacobian(const std::string& s, RoswJacobian& j) {
  if (s == "fixedmw")
    j = RoswJacobian::FixedMW;
  else if (s == "dropped")
    j = RoswJacobian::Dropped;
  else if (s == "full")
    j = RoswJacobian::Full;
  else
    return false;
  return true;
}

// The pattern and LU schedule of a Jacobian version, once per mechanism:
// minimum degree for the sparse ones, natural order for the dense one.
struct RoswLinearAlgebra {
  SparsePattern pattern;
  LuSymbolic lu;

  RoswLinearAlgebra(const MechanismTables& mt, RoswJacobian j) {
    if (j == RoswJacobian::Full) {
      pattern = dense_pattern(mt.ns + 1);
      lu = symbolic_lu(pattern, natural_order(pattern.n));
    } else {
      pattern =
          jacobian_pattern(mt, j == RoswJacobian::FixedMW ? ThirdBody::Exact : ThirdBody::Dropped);
      lu = symbolic_lu(pattern, minimum_degree_order(pattern));
    }
  }
};

class ReactorProblem : public RoswProblem {
public:
  ReactorProblem(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, OpenSMOKE::KineticsMap_CHEMKIN& kin,
                 const RoswLinearAlgebra& la, RoswJacobian j)
      : RoswProblem(la.pattern, la.lu),
        thermo_(thermo),
        kin_(kin),
        jac_(j),
        scratch_(static_cast<int>(thermo.NumberOfSpecies())) {}

  // The state's pressure [Pa] and frozen rho [kg/m^3], cp [J/(kg K)], before
  // each integration (ignored with variable properties). Resets the counters.
  void set_state(double P, double rho, double cp) {
    P_ = P;
    rho_ = rho;
    cp_ = cp;
    counters = RoswCounters{};
  }

  // variable: rho and cp of the state at each RHS call (reactor_rhs), and
  // the Jacobian of that RHS. With variable and frozen_jacobian, the
  // Jacobian is instead the frozen-property one at the rho and cp of the
  // state where J is evaluated: what a kernel gets that keeps the frozen
  // Jacobian's formulas and only evaluates rho and cp (docs/jacobian.md,
  // "Variable rho and cp").
  void set_properties(bool variable, bool frozen_jacobian = false) {
    variable_ = variable;
    frozen_jacobian_ = variable && frozen_jacobian;
  }

  // rad: the optically thin radiation in the RHS (not owned), or nullptr
  // (off). The Jacobian leaves it out, as the GPU kernels' J does, unless
  // in_jacobian: then J is the difference quotient of the RHS with radiation
  // (docs/rosenbrock.md, "Radiation").
  void set_radiation(CpuRadiation* rad, bool in_jacobian = false) {
    rad_ = rad;
    rad_jacobian_ = rad && in_jacobian;
  }

  // Every entry of the Jacobians that follow is multiplied by 1 + rel u, u
  // uniform in [-1, 1] from `seed`: a J that differs from this one by rel, as
  // an analytic J differs from a difference quotient. rel = 0 (default): off.
  // For the stand-ins of test_rosw_batch --check-the-check.
  void set_jacobian_noise(double rel, std::uint64_t seed) {
    noise_ = rel;
    rng_.seed(seed);
  }

protected:
  void eval_rhs(double, const double* y, double* f) override {
    reactor_rhs(thermo_, kin_, P_, rho_, cp_, y, f, scratch_, variable_, rad_);
  }

  void eval_jacobian(double, const double* y, double* J) override {
    const Formulation form =
        (jac_ == RoswJacobian::Full) ? Formulation::Full : Formulation::FixedMW;
    CpuRadiation* rad = rad_jacobian_ ? rad_ : nullptr;
    if (frozen_jacobian_) {
      double rho, cp;
      state_rho_cp(y, rho, cp);
      fd_jacobian(thermo_, kin_, form, P_, rho, cp, y, dense_, nullptr, nullptr, false, rad);
    } else {
      fd_jacobian(thermo_, kin_, form, P_, rho_, cp_, y, dense_, nullptr, nullptr, variable_, rad);
    }
    const SparsePattern& jp = pattern();
    const int n = jp.n;
    for (int r = 0; r < n; ++r)
      for (int e = jp.ptr[r]; e < jp.ptr[r + 1]; ++e)
        J[e] = dense_[static_cast<std::size_t>(r) * n + jp.idx[e]];
    if (noise_ > 0.) {
      std::uniform_real_distribution<double> u(-1., 1.);
      for (int e = 0; e < jp.nnz(); ++e)
        J[e] *= 1. + noise_ * u(rng_);
    }
  }

private:
  // rho and cp that reactor_rhs computes at y with variable properties.
  void state_rho_cp(const double* y, double& rho, double& cp) {
    const std::size_t ns = thermo_.NumberOfSpecies();
    const double T = std::clamp(y[ns], T_min, T_max);
    for (std::size_t k = 0; k < ns; ++k)
      scratch_.yc[k] = std::min(y[k], 1.);
    thermo_.SetTemperature(T);
    thermo_.SetPressure(P_);
    double MW = 0.;
    thermo_.MoleFractions_From_MassFractions(scratch_.x.data(), MW, scratch_.yc.data());
    rho = P_ * MW / (PhysicalConstants::R_J_kmol * T);
    cp = thermo_.cpMolar_Mixture_From_MoleFractions(scratch_.x.data())
         / thermo_.MolecularWeight_From_MoleFractions(scratch_.x.data());
  }

  OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo_;
  OpenSMOKE::KineticsMap_CHEMKIN& kin_;
  RoswJacobian jac_;
  bool variable_ = false, frozen_jacobian_ = false;
  CpuRadiation* rad_ = nullptr;
  bool rad_jacobian_ = false;
  RhsScratch scratch_;
  std::vector<double> dense_;  // [n * n] fd_jacobian's output
  double P_ = 0., rho_ = 0., cp_ = 0.;
  double noise_ = 0.;
  std::mt19937_64 rng_;
};
