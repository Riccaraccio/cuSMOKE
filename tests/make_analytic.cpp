// Analytic integrator test (docs/analytic.md): a batch of states of the toy
// mechanism tests/kinetics/analytic and their EXACT end states after dt, in
// the dataset format of batch_dataset.h, so that test_rosw_batch,
// test_cvode_batch, make_reference --from and compare_batch measure the true
// error of an integrator, not its agreement with another one.
//
//   make_analytic <kinetics-folder> <batch> <out-file> [options]
//
// <batch>:
//   chain1, chain2, chain3  Ai => Bi => Ci, k2 = 1e3 1/s, k1/k2 = 1e1, 1e4, 1e7
//                           (stiffness ratio); thermoneutral, T stays at T0.
//                           Random Ai, Bi, Ci; other species 0. Kind unknown.
//   runaway                 X => Y, Arrhenius, exothermic: T0 800-1400 K, Y_X
//                           0.3-1, the rest Y. Kind cold (under 1% of X
//                           burnt), burning (k(T0) dt > ln 2: fast from the
//                           start) or ignition (the rest).
// Every state: P 0.5-10 atm, rho0 and cp0 the ideal-gas density and the cp
// of the initial state (frozen over dt, as the integrators take them).
//
// Options:
//   --n N        states (default 1000)
//   --dt S       interval [s] (default 1e-3)
//   --seed S     random seed (default 20261120)
//
// The program checks that the mechanism has the properties the exact
// solutions need (analytic_solution.h): equal molecular weights, cp = a1 R
// with a common a1, a2..a5 = 0, identical low and high sets, irreversible
// first-order reactions without third body, falloff or PLOG. It also solves
// the runaway batch a second time with half the quadrature panels and prints
// the largest change, which bounds the error of the "exact" end states.
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable (CLAUDE.md).
#include "analytic_solution.h"
#include "batch_dataset.h"
#include "opensmoke/MechanismFromOpenSMOKE.h"
#include "opensmoke/ThermoFromOpenSMOKE.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string folder, batch, out;
  int n = 1000;
  double dt = 1e-3;
  unsigned seed = 20261120u;
};

bool parse(int argc, char** argv, Options& o) {
  if (argc < 4)
    return false;
  o.folder = argv[1];
  o.batch = argv[2];
  o.out = argv[3];
  for (int i = 4; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--n")
      o.n = std::atoi(v.c_str());
    else if (a == "--dt")
      o.dt = std::atof(v.c_str());
    else if (a == "--seed")
      o.seed = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10));
    else
      return false;
  }
  return (argc - 4) % 2 == 0 && o.n > 0 && o.dt > 0.;
}

int species_index(const std::vector<std::string>& names, const std::string& s) {
  const auto it = std::find(names.begin(), names.end(), s);
  if (it == names.end())
    throw std::runtime_error("species " + s + " not in the mechanism");
  return static_cast<int>(it - names.begin());
}

// Arrhenius parameters of the reaction from => to, which must be an
// irreversible first-order reaction with no other family.
struct Arrhenius {
  double lnA, beta, EoverR;
};

Arrhenius first_order(const MechanismTables& mt, int from, int to) {
  for (int r = 0; r < mt.nr; ++r) {
    const int rb = mt.reac_ptr[r], re = mt.reac_ptr[r + 1];
    const int pb = mt.prod_ptr[r], pe = mt.prod_ptr[r + 1];
    if (re - rb != 1 || pe - pb != 1 || mt.reac_idx[rb] != from || mt.prod_idx[pb] != to)
      continue;
    const auto in = [r](const std::vector<int>& v) {
      return std::find(v.begin(), v.end(), r) != v.end();
    };
    if (mt.reac_nu[rb] != 1. || mt.prod_nu[pb] != 1. || mt.reversible[r] || in(mt.tb_rxn)
        || in(mt.fo_rxn) || in(mt.plog_rxn))
      throw std::runtime_error("reaction " + std::to_string(r)
                               + " is not an irreversible first-order reaction");
    return {mt.lnA[r], mt.beta[r], mt.EoverR[r]};
  }
  throw std::runtime_error("no reaction " + std::to_string(from) + " => " + std::to_string(to));
}

// The thermodynamic assumptions of analytic_solution.h; returns a1.
double check_thermo(const ThermoTables& tt) {
  const double MW = tt.MW[0], a1 = tt.nasa_low[0];
  for (int k = 0; k < tt.ns; ++k) {
    if (tt.MW[k] != MW)
      throw std::runtime_error("species " + std::to_string(k) + ": molecular weights differ");
    for (int j = 0; j < 7; ++j)
      if (tt.nasa_low[7 * k + j] != tt.nasa_high[7 * k + j])
        throw std::runtime_error("species " + std::to_string(k) + ": NASA sets differ");
    if (tt.nasa_low[7 * k] != a1)
      throw std::runtime_error("species " + std::to_string(k) + ": a1 differs");
    for (int j = 1; j <= 4; ++j)
      if (tt.nasa_low[7 * k + j] != 0.)
        throw std::runtime_error("species " + std::to_string(k) + ": a2..a5 not zero");
  }
  return a1;
}

double a6(const ThermoTables& tt, int k) { return tt.nasa_low[7 * k + 5]; }

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, o)) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> chain1|chain2|chain3|runaway <out-file> "
                 "[--n N] [--dt S] [--seed S]\n",
                 argv[0]);
    return 2;
  }
  try {
    boost::filesystem::path folder = o.folder;
    OpenSMOKE::CheckKineticsFolder(folder);
    boost::property_tree::ptree ptree;
    boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
    OpenSMOKE::ThermodynamicsMap_CHEMKIN thermo(ptree, false);
    OpenSMOKE::KineticsMap_CHEMKIN kin(thermo, ptree, false);
    const MechanismTables mt = tables_from_opensmoke(kin, ptree);
    const ThermoTables tt = thermo_tables_from_opensmoke(ptree);
    const double a1 = check_thermo(tt), MW = tt.MW[0];
    const double cp0 = a1 * analytic_R / MW;  // J/(kg K), every state

    BatchDataset d;
    d.resize(o.n, mt.ns);
    d.species = thermo.NamesOfSpecies();
    d.mechanism = "analytic";
    d.batch = o.batch;
    d.integrator = "exact (analytic_solution.h)";
    d.dt = o.dt;
    const std::size_t nv = d.nv();
    std::mt19937_64 rng(o.seed);
    std::uniform_real_distribution<double> U(0., 1.);

    for (int s = 0; s < o.n; ++s) {
      d.P[s] = 101325. * (0.5 + 9.5 * U(rng));
      d.cp[s] = cp0;
    }
    std::printf("make_analytic: batch %s, %d states, dt = %g s, MW %g, cp %.6g J/(kg K)\n",
                o.batch.c_str(), o.n, o.dt, MW, cp0);

    if (o.batch == "chain1" || o.batch == "chain2" || o.batch == "chain3") {
      const std::string i = o.batch.substr(5);
      const int A = species_index(d.species, "A" + i), B = species_index(d.species, "B" + i),
                C = species_index(d.species, "C" + i);
      const Arrhenius r1 = first_order(mt, A, B), r2 = first_order(mt, B, C);
      if (r1.beta != 0. || r1.EoverR != 0. || r2.beta != 0. || r2.EoverR != 0.)
        throw std::runtime_error("chain " + i + ": rate constants depend on T");
      if (a6(tt, A) != a6(tt, B) || a6(tt, B) != a6(tt, C))
        throw std::runtime_error("chain " + i + ": heat of reaction not zero");
      const double k1 = std::exp(r1.lnA), k2 = std::exp(r2.lnA);
      std::printf("  A%s => B%s => C%s: k1 = %.6g 1/s, k2 = %.6g 1/s, k1 dt = %.3g, k2 dt = %.3g\n",
                  i.c_str(), i.c_str(), i.c_str(), k1, k2, k1 * o.dt, k2 * o.dt);
      double phimax = 0.;
      for (int s = 0; s < o.n; ++s) {
        double* y0 = &d.y0[s * nv];
        double* y1 = &d.y1[s * nv];
        const double T0 = 300. + 1700. * U(rng);
        const double a = 0.2 + 0.8 * U(rng), b = (1. - a) * U(rng), c = 1. - a - b;
        y0[A] = a;
        y0[B] = b;
        y0[C] = c;
        y0[d.ns] = T0;
        d.rho[s] = d.P[s] * MW / (analytic_R * T0);
        d.kind[s] = kind_unknown;
        // phi multiplies every rate constant (analytic_solution.h).
        const double phi = d.P[s] * MW / (analytic_R * T0 * d.rho[s]);
        phimax = std::max(phimax, std::abs(phi - 1.));
        const ChainEnd e = chain_exact(a, b, c, k1 * phi, k2 * phi, o.dt);
        y1[A] = e.A;
        y1[B] = e.B;
        y1[C] = e.C;
        y1[d.ns] = T0;
      }
      std::printf("  max |phi - 1| = %.1e\n", phimax);
    } else if (o.batch == "runaway") {
      const int X = species_index(d.species, "X"), Y = species_index(d.species, "Y");
      const Arrhenius r = first_order(mt, X, Y);
      std::vector<RunawayParams> par(o.n);
      for (int s = 0; s < o.n; ++s) {
        double* y0 = &d.y0[s * nv];
        RunawayParams& p = par[s];
        p.T0 = 800. + 600. * U(rng);
        p.X0 = 0.3 + 0.7 * U(rng);
        p.Y0 = 1. - p.X0;
        y0[X] = p.X0;
        y0[Y] = p.Y0;
        y0[d.ns] = p.T0;
        d.rho[s] = d.P[s] * MW / (analytic_R * p.T0);
        p.lnA = r.lnA;
        p.beta_T = r.beta;
        p.EoverR = r.EoverR;
        p.phi = d.P[s] * MW / (analytic_R * p.T0 * d.rho[s]);
        p.beta = analytic_R * (a6(tt, X) - a6(tt, Y)) / (MW * d.cp[s]);
      }
      std::printf("  X => Y: A = %.6g, beta = %g, E/R = %.6g K, adiabatic rise %.6g K per unit Y_X\n",
                  std::exp(r.lnA), r.beta, r.EoverR, par[0].beta);
      RunawayQuadrature fine;
      fine.du_max /= 2;
      fine.dT_max /= 2;
      double dmax_X = 0., dmax_T = 0.;
      int counts[3] = {0, 0, 0};
      for (int s = 0; s < o.n; ++s) {
        const RunawayParams& p = par[s];
        const RunawayEnd e = runaway_exact(p, o.dt), f = runaway_exact(p, o.dt, fine);
        dmax_X = std::max(dmax_X, std::abs(e.X - f.X) / (std::abs(f.X) + 1e-300));
        dmax_T = std::max(dmax_T, std::abs(e.T - f.T) / f.T);
        double* y1 = &d.y1[s * nv];
        y1[X] = e.X;
        y1[Y] = e.Y;
        y1[d.ns] = e.T;
        const double k0 = std::exp(p.lnA + p.beta_T * std::log(p.T0) - p.EoverR / p.T0);
        if (-std::expm1(-e.s) < 1e-2)
          d.kind[s] = kind_cold;
        else if (k0 * p.phi * o.dt > std::log(2.))
          d.kind[s] = kind_burning;
        else
          d.kind[s] = kind_ignition;
        ++counts[d.kind[s]];
      }
      std::printf("  kinds: %d cold, %d ignition, %d burning\n", counts[kind_cold],
                  counts[kind_ignition], counts[kind_burning]);
      std::printf("  half panels change the end states by at most %.1e (Y_X, relative), "
                  "%.1e (T, relative)\n",
                  dmax_X, dmax_T);
    } else {
      throw std::runtime_error("unknown batch " + o.batch);
    }

    std::vector<double> dT;
    for (int s = 0; s < o.n; ++s)
      dT.push_back(d.y1[s * nv + d.ns] - d.y0[s * nv + d.ns]);
    std::sort(dT.begin(), dT.end());
    std::printf("  T rise: median %.4g K, max %.4g K\n", dT[dT.size() / 2], dT.back());
    write_dataset(o.out, d);
    std::printf("make_analytic: wrote %s\n", o.out.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "make_analytic: %s\n", e.what());
    return 1;
  }
  return 0;
}
