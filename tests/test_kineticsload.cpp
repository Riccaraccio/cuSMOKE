// M1.4-M1.5: GPU kinetics (formation_rates, src/Kinetics.cu) against OpenSMOKE++
// on randomized states of a real mechanism (folder given as argv[1] by CMake):
//   1. rate of progress q of every reaction, worst error per reaction family;
//   2. formation rates wdot of every species;
//   3. heat release Q.
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable; the GPU side lives in kinetics_eval.cu.
//
// Errors are measured against the GROSS rates, not the net value. Near
// equilibrium q = forward - backward cancels, and wdot_k and Q are sums of
// terms of both signs, so a net value can be ~0 while each term is large;
// rounding in the terms then shows up as a huge relative error of the net. So:
//   q_r:    |q - q_ref| / (|forward_r| + |backward_r|)
//   wdot_k: |wdot - wdot_ref| / sum_r |nu_kr| (|forward_r| + |backward_r|)
//   Q:      |Q - Q_ref| / sum_k scale(wdot_k) |h_k|
// with the forward/backward rates from OpenSMOKE++. Target 1e-10 (CLAUDE.md).
//
// Third-body and falloff reactions get one more factor. Both codes compute
// M = c_tot + sum (eff-1) c, which cancels when a species with efficiency 0
// dominates the mixture (GRI-Mech's 2H+M<=>H2+M has H2/0/ H2O/0/ CO2/0/: in
// nearly pure H2, M ~ c_tot - c_H2 ~ the trace species). One ulp of c_tot then
// becomes a large relative error of M in either code. So the error of q is also
// divided by cond(M) = (c_tot + sum |eff-1| c) / |M|, the amplification of
// rounding by that sum (1 when no cancellation).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "kinetics_eval.h"
#include "opensmoke/ThermoFromOpenSMOKE.h"
#include "opensmoke/MechanismFromOpenSMOKE.h"  // the only OpenSMOKE++ include in this executable

namespace {

const double tol = 1e-10;
const double P_atm = 101325.;  // Pa

// Randomized states. Fixed seed: a failure reproduces on the next run.
struct States {
  std::vector<double> T, P, Y;  // Y[s*ns + k]
};

// T uniform in 300-3000 K. P log-uniform in 1e-3-1e3 atm, wider than PLOG
// tables usually span, so states fall below, inside and above them. Four
// composition kinds, in turn:
//   0: every species uniform in (0,1);
//   1: log-uniform over 1e-30..1 (wide dynamic range, many trace species);
//   2: half the species exactly zero (empty products, zero third bodies);
//   3: one dominant species, all others 1e-12 (dilute mixtures, M ~ c of one species).
// Mass fractions are normalized to sum 1.
States random_states(int n, int ns, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0., 1.);
  States st;
  st.T.resize(n);
  st.P.resize(n);
  st.Y.assign(static_cast<std::size_t>(n) * ns, 0.);
  for (int s = 0; s < n; ++s) {
    st.T[s] = 300. + 2700. * u(rng);
    st.P[s] = P_atm * std::pow(10., -3. + 6. * u(rng));
    double* y = &st.Y[static_cast<std::size_t>(s) * ns];
    const int dominant = static_cast<int>(u(rng) * ns) % ns;
    for (int k = 0; k < ns; ++k) {
      switch (s % 4) {
        case 0: y[k] = u(rng); break;
        case 1: y[k] = std::pow(10., -30. * u(rng)); break;
        case 2: y[k] = (u(rng) < 0.5) ? 0. : u(rng); break;
        case 3: y[k] = (k == dominant) ? 1. : 1e-12; break;
      }
    }
    if (s % 4 == 2)
      y[dominant] = std::max(y[dominant], 0.5);  // at least one species present
    double sum = 0.;
    for (int k = 0; k < ns; ++k)
      sum += y[k];
    for (int k = 0; k < ns; ++k)
      y[k] /= sum;
  }
  return st;
}

// OpenSMOKE++'s values for one state, plus the gross rates the errors are scaled by.
struct Reference {
  std::vector<double> q, fwd, bwd;  // [nr]
  std::vector<double> wdot, h, c;   // [ns]; h = h_k/RT; c [kmol/m^3]
  double Q = 0., cTot = 0.;
};

// The call sequence of OpenSMOKE++'s reactors: thermo and kinetics maps at T and
// P, concentrations from mole fractions, then rates.
void reference(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, OpenSMOKE::KineticsMap_CHEMKIN& kin,
               double T, double P, const double* y, Reference& ref) {
  const std::size_t ns = thermo.NumberOfSpecies();
  thermo.SetTemperature(T);
  thermo.SetPressure(P);
  kin.SetTemperature(T);
  kin.SetPressure(P);

  std::vector<double> x(ns), c(ns);
  double MW = 0.;
  thermo.MoleFractions_From_MassFractions(x.data(), MW, y);
  const double cTot = P / (PhysicalConstants::R_J_kmol * T);
  for (std::size_t k = 0; k < ns; ++k)
    c[k] = cTot * x[k];

  kin.ReactionRates(c.data(), cTot);
  ref.q = kin.GiveMeReactionRates();
  kin.GetForwardReactionRates(ref.fwd.data());
  // GetBackwardReactionRates writes the reversible reactions only (and *r = 0):
  // clear the buffer so irreversible reactions read 0.
  std::fill(ref.bwd.begin(), ref.bwd.end(), 0.);
  kin.GetBackwardReactionRates(ref.bwd.data());
  kin.FormationRates(ref.wdot.data());
  ref.Q = kin.HeatRelease(ref.wdot.data());
  ref.h = thermo.Species_H_over_RT();
  ref.c = c;
  ref.cTot = cTot;
}

// cond(M) of family row i (see the header): (c_tot + sum |eff-1| c) / |M|.
double m_condition(const std::vector<int>& ptr, const std::vector<int>& idx,
                   const std::vector<double>& eff, int i, const Reference& ref) {
  double M = ref.cTot, gross = ref.cTot;
  for (int j = ptr[i]; j < ptr[i + 1]; ++j) {
    M += eff[j] * ref.c[idx[j]];
    gross += std::abs(eff[j]) * ref.c[idx[j]];
  }
  return (M == 0.) ? std::numeric_limits<double>::infinity() : gross / std::abs(M);
}

// |got - want| / scale. A zero scale means every term is zero, so the value
// must be exactly zero too.
double scaled_error(double got, double want, double scale) {
  if (scale == 0.)
    return (got == want) ? 0. : std::numeric_limits<double>::infinity();
  return std::abs(got - want) / scale;
}

// Reaction family as the kernel sees it, from the tables.
enum Family { kPlain, kThirdBody, kLindemann, kTroe, kSRI, kPlog, kNumFamilies };
const char* family_name[kNumFamilies] = {"plain", "third body", "Lindemann", "Troe", "SRI", "PLOG"};

std::vector<int> families(const MechanismTables& mt) {
  std::vector<int> f(mt.nr, kPlain);
  for (int r : mt.tb_rxn)
    f[r] = kThirdBody;
  for (std::size_t i = 0; i < mt.fo_rxn.size(); ++i)
    f[mt.fo_rxn[i]] = (mt.fo_type[i] == kFalloffTroe) ? kTroe
                    : (mt.fo_type[i] == kFalloffSRI)  ? kSRI : kLindemann;
  for (int r : mt.plog_rxn)
    f[r] = kPlog;
  return f;
}

// Prints the first few failures in full, counts the rest.
struct FailureLog {
  int count = 0;
  void report(const char* what, int s, const States& st, int index, const char* detail,
              double got, double want, double err) {
    if (count++ < 10)
      std::fprintf(stderr, "FAIL %s %d%s%s, state %d (T = %.6g K, P = %.6g Pa): %.17g, "
                   "OpenSMOKE++ %.17g, error %.2e\n", what, index, *detail ? " " : "", detail,
                   s, st.T[s], st.P[s], got, want, err);
  }
};

}  // namespace

int main(int argc, char** argv) {
  // Folder with the OpenSMOKE++ preprocessor output (kinetics.xml); CMake passes it.
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <kinetics-folder> [states]\n", argv[0]);
    return 2;
  }
  const int n = (argc > 2) ? std::atoi(argv[2]) : 1000;
  boost::filesystem::path path_kinetics_input = argv[1];
  OpenSMOKE::CheckKineticsFolder(path_kinetics_input);

  boost::property_tree::ptree ptree;
  boost::property_tree::read_xml((path_kinetics_input / "kinetics.xml").string(), ptree);
  OpenSMOKE::ThermodynamicsMap_CHEMKIN thermodynamicsMap(ptree, false);
  OpenSMOKE::KineticsMap_CHEMKIN kineticsMap(thermodynamicsMap, ptree, false);

  const MechanismTables mt = tables_from_opensmoke(kineticsMap, ptree);
  const ThermoTables tt = thermo_tables_from_opensmoke(ptree);
  Mechanism mech(mt);
  Thermo thermo(tt);
  const int ns = mt.ns, nr = mt.nr;

  const std::vector<int> fam = families(mt);
  std::vector<int> tb_row(nr, -1), fo_row(nr, -1);   // reaction -> family row
  for (std::size_t i = 0; i < mt.tb_rxn.size(); ++i)
    tb_row[mt.tb_rxn[i]] = static_cast<int>(i);
  for (std::size_t i = 0; i < mt.fo_rxn.size(); ++i)
    fo_row[mt.fo_rxn[i]] = static_cast<int>(i);
  int fam_count[kNumFamilies] = {};
  for (int f : fam)
    ++fam_count[f];
  std::printf("kineticsload: ns = %d, nr = %d (plain %d, third body %d, Lindemann %d, Troe %d, "
              "SRI %d, PLOG %d), %d states\n", ns, nr, fam_count[kPlain], fam_count[kThirdBody],
              fam_count[kLindemann], fam_count[kTroe], fam_count[kSRI], fam_count[kPlog], n);

  const States st = random_states(n, ns, 20261020);
  const KineticsResults gpu = eval_kinetics(mech.view(), thermo.view(), st.T, st.P, st.Y);

  Reference ref;
  ref.fwd.resize(nr);
  ref.bwd.resize(nr);
  ref.wdot.resize(ns);
  std::vector<double> wscale(ns);
  double worst_q[kNumFamilies] = {}, worst_w = 0., worst_Q = 0.;
  FailureLog fq, fw, fQ;

  for (int s = 0; s < n; ++s) {
    reference(thermodynamicsMap, kineticsMap, st.T[s], st.P[s],
              &st.Y[static_cast<std::size_t>(s) * ns], ref);

    // 1. Rates of progress.
    for (int r = 0; r < nr; ++r) {
      const double got = gpu.q[static_cast<std::size_t>(s) * nr + r];
      double cond = 1.;
      if (tb_row[r] >= 0)
        cond = m_condition(mt.tb_ptr, mt.tb_idx, mt.tb_eff, tb_row[r], ref);
      else if (fo_row[r] >= 0)
        cond = m_condition(mt.fo_ptr, mt.fo_idx, mt.fo_eff, fo_row[r], ref);
      const double err = scaled_error(got, ref.q[r],
                                      (std::abs(ref.fwd[r]) + std::abs(ref.bwd[r])) * cond);
      worst_q[fam[r]] = std::max(worst_q[fam[r]], err);
      if (!(err <= tol))  // !(<=) also catches NaN
        fq.report("q of reaction", s, st, r, family_name[fam[r]], got, ref.q[r], err);
    }

    // 2. Formation rates: scale of species k = its gross production + destruction.
    std::fill(wscale.begin(), wscale.end(), 0.);
    for (int r = 0; r < nr; ++r) {
      const double gross = std::abs(ref.fwd[r]) + std::abs(ref.bwd[r]);
      for (int j = mt.reac_ptr[r]; j < mt.reac_ptr[r + 1]; ++j)
        wscale[mt.reac_idx[j]] += std::abs(mt.reac_nu[j]) * gross;
      for (int j = mt.prod_ptr[r]; j < mt.prod_ptr[r + 1]; ++j)
        wscale[mt.prod_idx[j]] += std::abs(mt.prod_nu[j]) * gross;
    }
    double Qscale = 0.;
    for (int k = 0; k < ns; ++k) {
      const double got = gpu.wdot[static_cast<std::size_t>(s) * ns + k];
      const double err = scaled_error(got, ref.wdot[k], wscale[k]);
      worst_w = std::max(worst_w, err);
      if (!(err <= tol))
        fw.report("wdot of species", s, st, k, thermodynamicsMap.NamesOfSpecies()[k].c_str(),
                  got, ref.wdot[k], err);
      Qscale += wscale[k] * std::abs(ref.h[k]);
    }

    // 3. Heat release (Q = -sum wdot_k h_k/RT * R T).
    Qscale *= PhysicalConstants::R_J_kmol * st.T[s];
    const double err = scaled_error(gpu.Q[s], ref.Q, Qscale);
    worst_Q = std::max(worst_Q, err);
    if (!(err <= tol))
      fQ.report("Q", s, st, 0, "", gpu.Q[s], ref.Q, err);
  }

  std::printf("kineticsload: max error q:");
  for (int f = 0; f < kNumFamilies; ++f)
    if (fam_count[f] > 0)
      std::printf(" %s %.1e", family_name[f], worst_q[f]);
  std::printf("; wdot %.1e; Q %.1e (target %.0e)\n", worst_w, worst_Q, tol);

  const int bad = fq.count + fw.count + fQ.count;
  if (bad > 0) {
    std::fprintf(stderr, "kineticsload: FAILED (%d q, %d wdot, %d Q mismatches)\n",
                 fq.count, fw.count, fQ.count);
    return 1;
  }
  return 0;
}
