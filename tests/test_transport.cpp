// cusmoke_transport_properties (C API, Phase 2: the premixed flame's
// transport, docs/flame-transport.md) against OpenSMOKE++'s
// TransportPropertiesMap_CHEMKIN, on flame-like states of a real mechanism
// (folder as argv[1], from CMake):
//   lambda   ThermalConductivity(X)              W/(m K)
//   gamma_k  MassDiffusionCoefficients(X)        m^2/s
//   theta_l  ThermalDiffusionRatios(X), light species only
// with X from Y as the flame computes it (ThermodynamicsMap's
// MoleFractions_From_MassFractions, Y as given).
//
// The batch mixes isolated states (the per-state path) with runs of states at
// one (T, P), as a flame Jacobian's columns at a grid point (the shared-matrix
// path), and repeats some run members as isolated states: those must come out
// bit for bit equal to their originals, since the flame mixes results of
// different batches as if one function computed them.
//
// Errors: lambda and gamma relative; theta relative to the largest |theta| of
// the state (theta changes sign). Target 1e-10 (CLAUDE.md).
//
// --bench P [R]: time a flame Jacobian's batch of P points (per point the base
// state, ns perturbed Y and a perturbed T), R calls (default 5).
#include "cusmoke/cusmoke.h"

#include "OpenSMOKEpp"
#include "maps/Maps_CHEMKIN"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

const double tol = 1e-10;

struct States {
  int n = 0, ns = 0;
  std::vector<double> y;  // n * (ns+1), T last
  std::vector<double> P;  // n
  void push(const double* yi, double p) {
    y.insert(y.end(), yi, yi + ns + 1);
    P.push_back(p);
    ++n;
  }
};

// A flame-like state: traces log-uniform from 1e-14 to 1, sum Y between 0.98
// and 1.02, three slightly negative traces (as test_capi_sources).
void random_state(std::mt19937_64& rng, int ns, double* yi, double& P) {
  std::uniform_real_distribution<double> u(0., 1.);
  double sum = 0.;
  for (int k = 0; k < ns; ++k) {
    yi[k] = std::pow(10., -14. * u(rng));
    sum += yi[k];
  }
  const double target = 0.98 + 0.04 * u(rng);
  for (int k = 0; k < ns; ++k)
    yi[k] *= target / sum;
  for (int j = 0; j < 3; ++j)
    yi[(int)(u(rng) * ns) % ns] = -1e-10 * u(rng);
  yi[ns] = 300. + 2200. * u(rng);
  P = 101325. * (0.5 + 1.5 * u(rng));
}

// Isolated states; runs of `run` states at one (T, P), each a base state and
// copies with one Y perturbed (a Jacobian's columns); then copies of run
// members, each between two isolated states. copies[c] = {copy, original}.
States test_states(int ns, int singles, int runs, int run, std::uint64_t seed,
                   std::vector<std::pair<int, int>>& copies) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0., 1.);
  States s;
  s.ns = ns;
  std::vector<double> yi(ns + 1);
  double P;
  for (int i = 0; i < singles; ++i) {
    random_state(rng, ns, yi.data(), P);
    s.push(yi.data(), P);
  }
  std::vector<int> members;
  for (int r = 0; r < runs; ++r) {
    random_state(rng, ns, yi.data(), P);
    for (int c = 0; c < run; ++c) {
      std::vector<double> yc = yi;
      if (c > 0) {
        const int k = (c - 1) % ns;
        yc[k] += 1e-8 * std::max(std::fabs(yc[k]), 1e-10);
      }
      members.push_back(s.n);
      s.push(yc.data(), P);
    }
  }
  random_state(rng, ns, yi.data(), P);
  s.push(yi.data(), P);
  for (int c = 0; c < 30 && !members.empty(); ++c) {
    const int orig = members[(std::size_t)(u(rng) * members.size()) % members.size()];
    std::vector<double> yc(s.y.begin() + (std::size_t)orig * (ns + 1),
                           s.y.begin() + (std::size_t)(orig + 1) * (ns + 1));
    copies.push_back({s.n, orig});
    s.push(yc.data(), s.P[orig]);
    random_state(rng, ns, yi.data(), P);
    s.push(yi.data(), P);
  }
  return s;
}

int bench(cusmoke_t h, int ns, int points, int repeats) {
  std::mt19937_64 rng(20261209);
  States s;
  s.ns = ns;
  std::vector<double> yi(ns + 1);
  double P;
  for (int p = 0; p < points; ++p) {
    random_state(rng, ns, yi.data(), P);
    s.push(yi.data(), P);
    for (int k = 0; k <= ns; ++k) {
      std::vector<double> yc = yi;
      yc[k] += 1e-8 * std::max(std::fabs(yc[k]), k == ns ? 1. : 1e-10);
      s.push(yc.data(), P);
    }
  }
  const int nl = cusmoke_transport_num_light(h);
  std::vector<double> lambda(s.n), gamma((std::size_t)s.n * ns), theta((std::size_t)s.n * nl);
  std::printf("bench: %d points, %d states, %d species\n", points, s.n, ns);
  for (int r = 0; r < repeats; ++r) {
    cusmoke_stats st;
    if (cusmoke_transport_properties(h, s.n, s.y.data(), s.P.data(), lambda.data(), gamma.data(),
                                     theta.data(), &st)
        != CUSMOKE_SUCCESS) {
      std::fprintf(stderr, "cusmoke_transport_properties: %s\n", cusmoke_last_error());
      return 1;
    }
    std::printf("  call %d: %.4f s (host %.4f, transfers %.4f, kernels %.4f), shared %lld, "
                "%.1f MB on the device\n",
                r, st.seconds, st.seconds_host, st.seconds_transfer, st.seconds_transport,
                st.transport_shared, st.device_bytes / 1e6);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <kinetics-folder> [--bench points [repeats]]\n", argv[0]);
    return 2;
  }
  const std::string folder = argv[1];

  cusmoke_t h = nullptr;
  if (cusmoke_init(folder.c_str(), nullptr, &h) != CUSMOKE_SUCCESS) {
    std::fprintf(stderr, "cusmoke_init: %s\n", cusmoke_last_error());
    return 1;
  }
  const int ns = cusmoke_num_species(h), nv = ns + 1;
  const int nl = cusmoke_transport_num_light(h);
  if (nl < 0) {
    std::fprintf(stderr, "no transport data\n");
    return 1;
  }
  if (argc > 3 && std::string(argv[2]) == "--bench") {
    const int r = bench(h, ns, std::atoi(argv[3]), argc > 4 ? std::atoi(argv[4]) : 5);
    cusmoke_free(h);
    return r;
  }

  // OpenSMOKE++ on the CPU.
  boost::property_tree::ptree ptree;
  boost::property_tree::read_xml(folder + "/kinetics.xml", ptree);
  OpenSMOKE::ThermodynamicsMap_CHEMKIN thermo(ptree, false);
  OpenSMOKE::TransportPropertiesMap_CHEMKIN transport(ptree);
  if ((int)thermo.NumberOfSpecies() != ns) {
    std::fprintf(stderr, "species: %d vs %u\n", ns, thermo.NumberOfSpecies());
    return 1;
  }
  const std::vector<unsigned int>& light_os = transport.iThermalDiffusionRatios();
  bool light_ok = (int)light_os.size() == nl;
  for (int l = 0; light_ok && l < nl; ++l)
    light_ok = cusmoke_transport_light_species(h, l) == (int)light_os[l] - 1;
  if (!light_ok) {
    std::fprintf(stderr, "light species differ from OpenSMOKE++'s\n");
    return 1;
  }

  std::vector<std::pair<int, int>> copies;
  const int run = ns + 2;  // a Jacobian's columns at one point
  const States st = test_states(ns, 200, 6, run, 20261209, copies);
  const int n = st.n;

  std::vector<double> lambda(n, -1.), gamma((std::size_t)n * ns, -1.), theta((std::size_t)n * nl);
  cusmoke_stats stats;
  if (cusmoke_transport_properties(h, n, st.y.data(), st.P.data(), lambda.data(), gamma.data(),
                                   theta.data(), &stats)
      != CUSMOKE_SUCCESS) {
    std::fprintf(stderr, "cusmoke_transport_properties: %s\n", cusmoke_last_error());
    return 1;
  }

  int failures = 0;
  if (stats.transport_shared != 6LL * run) {
    std::printf("FAIL shared-matrix states: %lld, expected %d\n", stats.transport_shared, 6 * run);
    ++failures;
  }

  double e_lambda = 0., e_gamma = 0., e_theta = 0.;
  int w_lambda = -1, w_gamma = -1, w_theta = -1;
  std::vector<double> X(ns), g(ns), t(ns);
  for (int i = 0; i < n; ++i) {
    const double* yi = &st.y[(std::size_t)i * nv];
    double mw;
    thermo.MoleFractions_From_MassFractions(X.data(), mw, yi);
    transport.SetTemperature(yi[ns]);
    transport.SetPressure(st.P[i]);
    const double lam = transport.ThermalConductivity(X.data());
    transport.MassDiffusionCoefficients(g.data(), X.data(), false);
    transport.ThermalDiffusionRatios(t.data(), X.data());

    const double el = std::fabs(lambda[i] - lam) / std::fabs(lam);
    if (!(el <= e_lambda)) {
      e_lambda = el;
      w_lambda = i;
    }
    for (int k = 0; k < ns; ++k) {
      const double eg = std::fabs(gamma[(std::size_t)i * ns + k] - g[k]) / std::fabs(g[k]);
      if (!(eg <= e_gamma)) {
        e_gamma = eg;
        w_gamma = i;
      }
    }
    double tmax = 0.;
    for (int l = 0; l < nl; ++l)
      tmax = std::max(tmax, std::fabs(t[light_os[l] - 1]));
    for (int l = 0; l < nl; ++l) {
      const double et =
          std::fabs(theta[(std::size_t)i * nl + l] - t[light_os[l] - 1]) / std::max(tmax, 1e-300);
      if (!(et <= e_theta)) {
        e_theta = et;
        w_theta = i;
      }
    }
  }
  std::printf("%d states (%lld in %d runs of %d), %d species, %d light\n", n,
              stats.transport_shared, 6, run, ns, nl);
  std::printf("  max rel. error lambda %.3e (state %d), gamma %.3e (state %d), theta %.3e (state %d)\n",
              e_lambda, w_lambda, e_gamma, w_gamma, e_theta, w_theta);
  if (!(e_lambda <= tol) || !(e_gamma <= tol) || !(e_theta <= tol)) {
    std::printf("FAIL errors above %.0e\n", tol);
    ++failures;
  }

  // Bit for bit: a run member and its isolated copy
  int differ = 0;
  for (const auto& c : copies) {
    const int a = c.first, b = c.second;
    if (std::memcmp(&lambda[a], &lambda[b], sizeof(double)) != 0
        || std::memcmp(&gamma[(std::size_t)a * ns], &gamma[(std::size_t)b * ns],
                       sizeof(double) * ns) != 0
        || std::memcmp(&theta[(std::size_t)a * nl], &theta[(std::size_t)b * nl],
                       sizeof(double) * nl) != 0)
      ++differ;
  }
  std::printf("  %zu isolated copies of run members: %d differ from their originals\n",
              copies.size(), differ);
  if (differ) {
    std::printf("FAIL the two paths differ\n");
    ++failures;
  }

  // Same batch without theta: lambda and gamma unchanged
  {
    std::vector<double> l2(n), g2((std::size_t)n * ns);
    if (cusmoke_transport_properties(h, n, st.y.data(), st.P.data(), l2.data(), g2.data(), nullptr,
                                     nullptr)
            != CUSMOKE_SUCCESS
        || std::memcmp(l2.data(), lambda.data(), sizeof(double) * n) != 0
        || std::memcmp(g2.data(), gamma.data(), sizeof(double) * g2.size()) != 0) {
      std::printf("FAIL the call without theta differs\n");
      ++failures;
    }
  }

  // Errors: a bad state, NULL outputs; n = 0 is valid
  {
    std::vector<double> bad(st.y.begin(), st.y.begin() + 2 * nv);
    bad[nv + ns] = -1.;
    if (cusmoke_transport_properties(h, 2, bad.data(), st.P.data(), lambda.data(), gamma.data(),
                                     nullptr, nullptr)
        != CUSMOKE_ERROR_INVALID_ARGUMENT) {
      std::printf("FAIL T < 0 accepted\n");
      ++failures;
    }
    if (cusmoke_transport_properties(h, 1, st.y.data(), st.P.data(), lambda.data(), nullptr,
                                     nullptr, nullptr)
        != CUSMOKE_ERROR_INVALID_ARGUMENT) {
      std::printf("FAIL NULL gamma accepted\n");
      ++failures;
    }
    if (cusmoke_transport_properties(h, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)
        != CUSMOKE_SUCCESS) {
      std::printf("FAIL n = 0: %s\n", cusmoke_last_error());
      ++failures;
    }
  }

  cusmoke_free(h);
  std::printf(failures ? "FAILED\n" : "PASSED\n");
  return failures ? 1 : 0;
}
