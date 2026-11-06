// M3.4: the device Jacobian of the batch-reactor RHS against a finite-difference
// Jacobian on the CPU (fd_jacobian.h, FixedMW formulation), entry by entry in
// the pattern of jacobian_pattern(Exact).
//
//   test_jacobian <kinetics-folder> [--states N] [--dataset FILE] [--tol X]
//
// States: N physical states (default 8, physical_states in fd_jacobian.h), or
// the initial states y0 of a reference dataset (make_reference, M3.2) with its
// rho and cp. Host-only translation unit: OpenSMOKE++ may be included in only
// one per executable; the GPU side lives in jacobian_eval.cu.
//
// Entry (k, m) passes when |J - J_fd| <= tol |J_fd| + 100 noise_km, where
// noise_km (fd_jacobian.h) is what the differences cannot resolve: roundoff
// of f_k (eps times its gross scale) over the step h_m, plus 1e-18 of the
// largest |J_fd| of the state: species with zero net coefficient in several
// reactions (AR in GRI) have no gross scale in the tables, yet OpenSMOKE++'s
// f_k for them moves by roundoff, about 1e-15 in J, which cannot matter in
// I - gamma J. The error reported is |J - J_fd| in units
// of that bound. Default tol 1e-6, the accuracy of the differences, not of an
// analytic Jacobian.
#include "JacobianPattern.h"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "batch_dataset.h"
#include "fd_jacobian.h"  // the only OpenSMOKE++ include in this executable
#include "jacobian_eval.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <kinetics-folder> [--states N] [--dataset FILE] [--tol X]\n",
                 argv[0]);
    return 2;
  }
  int nstates = 8;
  double tol = 1e-6;
  std::string dataset;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--states") && i + 1 < argc)
      nstates = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--dataset") && i + 1 < argc)
      dataset = argv[++i];
    else if (!std::strcmp(argv[i], "--tol") && i + 1 < argc)
      tol = std::atof(argv[++i]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }

  boost::filesystem::path folder = argv[1];
  OpenSMOKE::CheckKineticsFolder(folder);
  boost::property_tree::ptree ptree;
  boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
  OpenSMOKE::ThermodynamicsMap_CHEMKIN thermoMap(ptree, false);
  OpenSMOKE::KineticsMap_CHEMKIN kineticsMap(thermoMap, ptree, false);
  const MechanismTables mt = tables_from_opensmoke(kineticsMap, ptree);
  const ThermoTables tt = thermo_tables_from_opensmoke(ptree);
  Mechanism mech(mt);
  Thermo thermo(tt);
  const int ns = mt.ns, n = ns + 1;
  const SparsePattern pat = jacobian_pattern(mt, ThirdBody::Exact);
  const int nnz = pat.nnz();

  std::vector<double> y, P, rho, cp;
  if (!dataset.empty()) {
    const BatchDataset d = read_dataset(dataset);
    if (d.ns != ns) {
      std::fprintf(stderr, "%s has ns = %d, the mechanism %d\n", dataset.c_str(), d.ns, ns);
      return 2;
    }
    nstates = std::min(nstates, d.n);
    y.assign(d.y0.begin(), d.y0.begin() + static_cast<std::size_t>(nstates) * n);
    P.assign(d.P.begin(), d.P.begin() + nstates);
    rho.assign(d.rho.begin(), d.rho.begin() + nstates);
    cp.assign(d.cp.begin(), d.cp.begin() + nstates);
  } else {
    y = physical_states(nstates, ns, P, 20261030);
    rho.resize(nstates);
    cp.resize(nstates);
    for (int s = 0; s < nstates; ++s)
      mixture_rho_cp(thermoMap, y[s * n + ns], P[s], &y[s * n], rho[s], cp[s]);
  }
  std::printf("jacobian: %s, ns %d, nnz %d, %d states%s%s\n",
              folder.parent_path().filename().string().c_str(), ns, nnz, nstates,
              dataset.empty() ? "" : " from ", dataset.c_str());

  const std::vector<double> J = eval_jacobian(mech.view(), thermo.view(), pat, y, P, rho, cp);
  if (J.empty()) {
    std::printf("jacobian: device Jacobian not implemented (tests/jacobian_eval.cu)\n");
    return 1;
  }

  const std::vector<std::string> names = thermoMap.NamesOfSpecies();
  auto name = [&](int i) { return i < ns ? names[i] : std::string("T"); };
  double worst = 0.;
  int worst_s = 0, worst_e = 0;
  long long nan = 0, over = 0;
  std::vector<double> fd, noise, scale;
  for (int s = 0; s < nstates; ++s) {
    rhs_scales(thermoMap, kineticsMap, mt, P[s], rho[s], cp[s], &y[s * n], scale);
    fd_jacobian(thermoMap, kineticsMap, Formulation::FixedMW, P[s], rho[s], cp[s], &y[s * n], fd,
                &scale, &noise);
    double jmax = 0.;
    for (double v : fd)
      jmax = std::max(jmax, std::abs(v));
    for (int k = 0; k < n; ++k) {
      for (int e = pat.ptr[k]; e < pat.ptr[k + 1]; ++e) {
        const int m = pat.idx[e];
        const double got = J[static_cast<std::size_t>(s) * nnz + e], want = fd[k * n + m];
        if (std::isnan(got)) {
          if (++nan <= 5)
            std::printf("  NaN: state %d, d f(%s) / d %s\n", s, name(k).c_str(), name(m).c_str());
          continue;
        }
        const double bound = tol * std::abs(want) + 100. * noise[k * n + m] + 1e-18 * jmax;
        const double err =
            bound > 0. ? std::abs(got - want) / bound : (got == want ? 0. : INFINITY);
        over += (err > 1.);
        if (err > worst) {
          worst = err;
          worst_s = s;
          worst_e = e;
        }
      }
    }
  }
  {
    const int k = static_cast<int>(std::upper_bound(pat.ptr.begin(), pat.ptr.end(), worst_e)
                                   - pat.ptr.begin())
                  - 1;
    const int m = pat.idx[worst_e];
    std::printf(
        "  worst: state %d, d f(%s) / d %s: %.2e of the bound (tol %.0e; %lld entries over, "
        "%lld NaN)\n",
        worst_s, name(k).c_str(), name(m).c_str(), worst, tol, over, nan);
  }
  if (nan || over) {
    std::printf("jacobian: FAILED\n");
    return 1;
  }
  std::printf("jacobian: passed\n");
  return 0;
}
