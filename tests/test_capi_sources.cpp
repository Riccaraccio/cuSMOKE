// cusmoke_source_terms (C API, Phase 2) against OpenSMOKE++, on flame-like
// states of a real mechanism (folder as argv[1], from CMake):
//   sources[k]  = MW_k wdot_k   [kg/(m^3 s)], what the premixed flame calls omega_
//   sources[ns] = Q             [W/m^3],      the flame's Q_
// with both kernels (warp per state, the default, and thread per state).
//
// The states are what a flame's Newton iterates look like: T from 300 to
// 2500 K, P around 1 atm, mass fractions that need not sum to 1 and a few
// that are slightly negative (and, rarely, a dominant one slightly above 1,
// which both sides take as 1: the API's documented bound). OpenSMOKE++ computes the rates as the flame's
// Properties() does (concentrations c_tot x_k, x from Y as given), so the two
// must agree to rounding: errors in units of the gross rates
// (opensmoke_reference.h), target 1e-10 (CLAUDE.md).
//
// This program links libcusmoke_c.so next to its own OpenSMOKE++, as the flame
// solver does: the library's copy stays hidden.
#include "cusmoke/cusmoke.h"
#include "opensmoke_reference.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

const double tol = 1e-10;

struct States {
  int n = 0, ns = 0;
  std::vector<double> y;  // n * (ns+1), T last
  std::vector<double> P;  // n
};

// Fixed seed: a failure reproduces on the next run.
States flame_states(int n, int ns, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0., 1.);
  States s;
  s.n = n;
  s.ns = ns;
  s.y.assign((std::size_t)n * (ns + 1), 0.);
  s.P.resize(n);
  for (int i = 0; i < n; ++i) {
    double* yi = &s.y[(std::size_t)i * (ns + 1)];
    double sum = 0.;
    for (int k = 0; k < ns; ++k) {
      // log-uniform from 1e-14 to 1: most species are traces, as in a flame
      yi[k] = std::pow(10., -14. * u(rng));
      sum += yi[k];
    }
    // sum Y between 0.98 and 1.02: a Newton iterate is not normalized
    const double target = 0.98 + 0.04 * u(rng);
    for (int k = 0; k < ns; ++k)
      yi[k] *= target / sum;
    // a few slightly negative traces (iterates undershoot near zero)
    for (int j = 0; j < 3; ++j)
      yi[(int)(u(rng) * ns) % ns] = -1e-10 * u(rng);
    yi[ns] = 300. + 2200. * u(rng);
    s.P[i] = 101325. * (0.5 + 1.5 * u(rng));
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <kinetics-folder> [states]\n", argv[0]);
    return 2;
  }
  const std::string folder = argv[1];
  const int n = argc > 2 ? std::atoi(argv[2]) : 500;

  // OpenSMOKE++ on the CPU.
  boost::property_tree::ptree ptree;
  boost::property_tree::read_xml(folder + "/kinetics.xml", ptree);
  OpenSMOKE::ThermodynamicsMap_CHEMKIN thermo(ptree, false);
  OpenSMOKE::KineticsMap_CHEMKIN kin(thermo, ptree, false);
  const MechanismTables mt = tables_from_opensmoke(kin, ptree);
  const int ns = mt.ns, nv = ns + 1;
  const States st = flame_states(n, ns, 20261201);

  std::vector<double> want((std::size_t)n * nv), wscale_mw((std::size_t)n * nv);
  {
    Reference ref(ns, mt.nr);
    std::vector<double> ws;
    for (int i = 0; i < n; ++i) {
      // The documented bound of cusmoke_source_terms, Y_k > 1 taken as 1 (the
      // reactor RHS's; OpenSMOKE++ does not bound): a few generated states
      // have one dominant species slightly above 1.
      const double* yi = &st.y[(std::size_t)i * nv];
      std::vector<double> yc(yi, yi + ns);
      for (double& v : yc)
        v = std::min(v, 1.);
      reference(thermo, kin, yi[ns], st.P[i], yc.data(), ref);
      wdot_scales(mt, ref, ws);
      for (int k = 0; k < ns; ++k) {
        want[(std::size_t)i * nv + k] = thermo.MW(k) * ref.wdot[k];
        wscale_mw[(std::size_t)i * nv + k] = thermo.MW(k) * ws[k];
      }
      want[(std::size_t)i * nv + ns] = ref.Q;
      wscale_mw[(std::size_t)i * nv + ns] = heat_release_scale(ws, ref, yi[ns]);
    }
  }

  int failures = 0;
  for (int warp = 1; warp >= 0; --warp) {
    cusmoke_options o = cusmoke_default_options();
    o.warp_per_state = warp;
    cusmoke_t h = nullptr;
    if (cusmoke_init(folder.c_str(), &o, &h) != CUSMOKE_SUCCESS) {
      std::fprintf(stderr, "cusmoke_init: %s\n", cusmoke_last_error());
      return 1;
    }
    if (cusmoke_num_species(h) != ns) {
      std::fprintf(stderr, "species: %d vs %d\n", cusmoke_num_species(h), ns);
      return 1;
    }
    std::vector<double> got((std::size_t)n * nv, -1.);
    cusmoke_stats stats;
    if (cusmoke_source_terms(h, n, st.y.data(), st.P.data(), got.data(), &stats)
        != CUSMOKE_SUCCESS) {
      std::fprintf(stderr, "cusmoke_source_terms: %s\n", cusmoke_last_error());
      return 1;
    }

    double max_w = 0., max_q = 0.;
    int worst_w = -1, worst_q = -1;
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < ns; ++k) {
        const std::size_t j = (std::size_t)i * nv + k;
        const double e = scaled_error(got[j], want[j], wscale_mw[j]);
        if (!(e <= max_w)) {
          max_w = e;
          worst_w = i;
        }
      }
      const std::size_t j = (std::size_t)i * nv + ns;
      const double e = scaled_error(got[j], want[j], wscale_mw[j]);
      if (!(e <= max_q)) {
        max_q = e;
        worst_q = i;
      }
    }
    const bool ok = max_w <= tol && max_q <= tol;
    failures += !ok;
    std::printf("%s per state: %d states, max error MW*wdot %.2e (state %d), Q %.2e (state %d)"
                "  [kernel %.3f ms, transfers %.3f ms, host %.3f ms]  %s\n",
                warp ? "warp  " : "thread", n, max_w, worst_w, max_q, worst_q,
                1e3 * stats.seconds_sources, 1e3 * stats.seconds_transfer,
                1e3 * stats.seconds_host, ok ? "ok" : "FAIL");

    if (!ok) {  // the worst state: its inputs and worst species, to see what differs
      const int i = max_w > tol ? worst_w : worst_q;
      const double* yi = &st.y[(std::size_t)i * nv];
      std::printf("  state %d: T %.6g K, P %.6g Pa; negative Y:", i, yi[ns], st.P[i]);
      for (int k = 0; k < ns; ++k)
        if (yi[k] < 0.)
          std::printf(" %s %.3g", thermo.NamesOfSpecies()[k].c_str(), yi[k]);
      std::printf("\n");
      for (int k = 0; k <= ns; ++k) {
        const std::size_t j = (std::size_t)i * nv + k;
        const double e = scaled_error(got[j], want[j], wscale_mw[j]);
        if (e > tol)
          std::printf("  %-10s got %.10e want %.10e scale %.3e error %.2e\n",
                      k < ns ? thermo.NamesOfSpecies()[k].c_str() : "Q", got[j], want[j],
                      wscale_mw[j], e);
      }
    }

    // Invalid input: the call fails, names the state, leaves sources alone.
    std::vector<double> bad = st.y;
    bad[(std::size_t)1 * nv + ns] = -1.;  // T < 0 in state 1
    std::vector<double> untouched((std::size_t)n * nv, 7.);
    if (cusmoke_source_terms(h, n, bad.data(), st.P.data(), untouched.data(), nullptr)
            != CUSMOKE_ERROR_INVALID_ARGUMENT
        || untouched[0] != 7.) {
      std::fprintf(stderr, "a state with T < 0 was not refused cleanly\n");
      ++failures;
    }
    if (cusmoke_source_terms(h, 0, nullptr, nullptr, nullptr, nullptr) != CUSMOKE_SUCCESS) {
      std::fprintf(stderr, "n = 0 must be a valid empty call\n");
      ++failures;
    }
    cusmoke_free(h);
  }
  return failures ? 1 : 0;
}
