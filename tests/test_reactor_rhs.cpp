// M3.1: GPU batch-reactor RHS (batch_rhs, src/Reactor.cuh) against a CPU
// reference built on OpenSMOKE++, on randomized states of a real mechanism
// (folder given as argv[1] by CMake; optional argv[2]: number of states).
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable; the GPU side lives in rhs_eval.cu.
//
// The reference is reactor_rhs (opensmoke_reference.h), the reactor of
// ReactorDevice.cuh written out on the CPU, which make_reference (M3.2) also
// integrates:
//   T <- clamp(T, 200 K, 5000 K), Y_k <- min(Y_k, 1) (no lower bound)
//   wdot_k, Q from OpenSMOKE++ at the bounded (T, P, Y)
//   dY_k/dt = MW_k wdot_k / rho,  dT/dt = Q / (rho cp)
// with rho and cp per state, frozen inputs. The test gives the mixture values
// of the clamped state (any positive values would do: f is linear in 1/rho).
//
// Errors are scaled by the gross rates (opensmoke_reference.h), carried
// through the same factors: MW_k/rho for dY_k/dt, 1/(rho cp) for dT/dt.
// Target 1e-10 (CLAUDE.md).
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "opensmoke_reference.h"  // the only OpenSMOKE++ include in this executable
#include "rhs_eval.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

const double tol = 1e-10;
const double P_atm = 101325.;  // Pa

// Randomized integrator states, y[s*(ns+1) + k] with T last. Fixed seed: a
// failure reproduces on the next run.
struct States {
  int n = 0, ns = 0;
  std::vector<double> y, P;
  double* at(int s) { return &y[static_cast<std::size_t>(s) * (ns + 1)]; }
  const double* at(int s) const { return &y[static_cast<std::size_t>(s) * (ns + 1)]; }
};

// P log-uniform in 1e-3-1e3 atm. T, in turn over s % 7: below the clamp
// (50-200 K), above it (5000-8000 K), exactly on a bound, else 300-3000 K.
// Composition, in turn over s % 5:
//   0: every species uniform in (0,1);
//   1: log-uniform over 1e-30..1 (wide dynamic range, many trace species);
//   2: half the species exactly zero;
//   3: one dominant species, all others 1e-12;
//   4: what an integrator can hand over: kind 0, then about a third of the
//      species negative (-1e-15 .. -1e-3) and one species above 1 (1 .. 1.1),
//      not renormalized.
// Kinds 0-3 are normalized to sum 1. Every state keeps one species > 0 after
// clamping, so the mixture is defined.
States random_states(int n, int ns, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0., 1.);
  States st;
  st.n = n;
  st.ns = ns;
  st.y.assign(static_cast<std::size_t>(n) * (ns + 1), 0.);
  st.P.resize(n);
  for (int s = 0; s < n; ++s) {
    double* y = st.at(s);
    st.P[s] = P_atm * std::pow(10., -3. + 6. * u(rng));
    switch (s % 7) {
      case 0:
        y[ns] = 50. + 150. * u(rng);
        break;
      case 1:
        y[ns] = T_max + 3000. * u(rng);
        break;
      case 2:
        y[ns] = (s % 2) ? T_min : T_max;
        break;
      default:
        y[ns] = 300. + 2700. * u(rng);
        break;
    }
    const int kind = s % 5;
    const int dominant = static_cast<int>(u(rng) * ns) % ns;
    for (int k = 0; k < ns; ++k) {
      switch (kind) {
        case 0:
        case 4:
          y[k] = u(rng);
          break;
        case 1:
          y[k] = std::pow(10., -30. * u(rng));
          break;
        case 2:
          y[k] = (u(rng) < 0.5) ? 0. : u(rng);
          break;
        case 3:
          y[k] = (k == dominant) ? 1. : 1e-12;
          break;
      }
    }
    if (kind == 2)
      y[dominant] = std::max(y[dominant], 0.5);  // at least one species present
    double sum = 0.;
    for (int k = 0; k < ns; ++k)
      sum += y[k];
    for (int k = 0; k < ns; ++k)
      y[k] /= sum;
    if (kind == 4) {
      for (int k = 0; k < ns; ++k)
        if (k != dominant && u(rng) < 1. / 3.)
          y[k] = -std::pow(10., -15. + 12. * u(rng));
      y[dominant] = 1. + 0.1 * u(rng);
    }
  }
  return st;
}

// Prints the first few failures in full, counts the rest.
struct FailureLog {
  int count = 0;
  void report(const char* what, int s, const States& st, const char* name, double got, double want,
              double err) {
    if (count++ < 10)
      std::fprintf(stderr,
                   "FAIL %s%s, state %d (T = %.6g K, P = %.6g Pa, kind %d): %.17g, "
                   "reference %.17g, error %.2e\n",
                   what, name, s, st.at(s)[st.ns], st.P[s], s % 5, got, want, err);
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
  const std::size_t nv = ns + 1;  // values per state

  const States st = random_states(n, ns, 20261027);

  // Reference pass 1: clamp, OpenSMOKE++ rates, and the frozen rho and cp of
  // the clamped state. Pass 2 (below) compares, once the GPU has these inputs.
  std::vector<double> rho(n), cp(n), dy_ref(st.y.size()), dy_scale(st.y.size());
  std::vector<double> yc(ns), wscale;
  Reference ref(ns, nr);
  RhsScratch scratch(ns);
  int clamped_T = 0, clamped_Y = 0;
  for (int s = 0; s < n; ++s) {
    const double* y = st.at(s);
    const double T = std::clamp(y[ns], T_min, T_max);
    bool any_Y = false;
    for (int k = 0; k < ns; ++k) {
      yc[k] = std::min(y[k], 1.);
      any_Y |= (yc[k] != y[k]);
    }
    clamped_T += (T != y[ns]);
    clamped_Y += any_Y;

    reference(thermodynamicsMap, kineticsMap, T, st.P[s], yc.data(), ref);
    rho[s] = st.P[s] * ref.MW / (PhysicalConstants::R_J_kmol * T);
    cp[s] = thermodynamicsMap.cpMolar_Mixture_From_MoleFractions(ref.x.data()) / ref.MW;

    wdot_scales(mt, ref, wscale);
    double* e = &dy_scale[s * nv];
    for (int k = 0; k < ns; ++k)
      e[k] = tt.MW[k] * wscale[k] / rho[s];
    e[ns] = heat_release_scale(wscale, ref, T) / (rho[s] * cp[s]);
    // From the unclamped state: reactor_rhs clamps on its own.
    reactor_rhs(thermodynamicsMap, kineticsMap, st.P[s], rho[s], cp[s], y, &dy_ref[s * nv],
                scratch);
  }
  std::printf("reactor_rhs: ns = %d, nr = %d, %d states (%d with T clamped, %d with Y clamped)\n",
              ns, nr, n, clamped_T, clamped_Y);

  const std::vector<double> dy = eval_reactor_rhs(mech.view(), thermo.view(), st.y, st.P, rho, cp);

  double worst_Y = 0., worst_T = 0.;
  FailureLog fY, fT;
  for (int s = 0; s < n; ++s) {
    for (std::size_t k = 0; k < nv; ++k) {
      const std::size_t i = s * nv + k;
      const double err = scaled_error(dy[i], dy_ref[i], dy_scale[i]);
      if (k < static_cast<std::size_t>(ns)) {
        worst_Y = std::max(worst_Y, err);
        if (!(err <= tol))  // !(<=) also catches NaN
          fY.report("dY/dt of ", s, st, thermodynamicsMap.NamesOfSpecies()[k].c_str(), dy[i],
                    dy_ref[i], err);
      } else {
        worst_T = std::max(worst_T, err);
        if (!(err <= tol))
          fT.report("dT/dt", s, st, "", dy[i], dy_ref[i], err);
      }
    }
  }
  std::printf("reactor_rhs: max error dY/dt %.1e, dT/dt %.1e (target %.0e)\n", worst_Y, worst_T,
              tol);

  if (fY.count + fT.count > 0) {
    std::fprintf(stderr, "reactor_rhs: FAILED (%d dY/dt, %d dT/dt mismatches)\n", fY.count,
                 fT.count);
    return 1;
  }
  return 0;
}
