// M3.4 plumbing on a real mechanism (folder as argv[1]): the Jacobian pattern
// against a finite-difference Jacobian from OpenSMOKE++, the fill and FLOPs of
// the LU in natural and minimum-degree order, and the fixed-pattern LU of
// I - gamma J without pivoting against Eigen's partial-pivoting LU.
//
//   test_jacobian_fd <kinetics-folder> [--states N] [--mtx DIR]
//
// Checks, on N states (default 4):
//   - every dependence of the FixedMW f (fd_jacobian.h) is in
//     jacobian_pattern(Exact): dependence_probe moves each y_m by a large step
//     and measures the change of each f_k against its gross scale; outside
//     the pattern it must stay below 1e-12 (roundoff of species with zero net
//     coefficient);
//   - for gamma = 1e-8 .. 1e-4 s, the schedule's LU without pivoting
//     (lu_reference.h, minimum-degree order) solves (I - gamma J) x = b with a
//     relative residual below 1e-10, like Eigen's PartialPivLU.
// Reports the largest finite-difference entry outside the pattern relative to
// the largest of its row (not 0: the same roundoff divided by a small step),
// how many pattern entries the probe sees (the rest are structurally
// possible but absent at these states), the smallest pivot relative to its
// row, and the size of the entries that ThirdBody::Dropped leaves out.
// --mtx DIR writes I - 1e-6 J of state 0 in Matrix Market format and the
// minimum-degree order, for tests/check_lu_fill.py (SciPy/SuperLU).
#include "JacobianPattern.h"
#include "fd_jacobian.h"  // the only OpenSMOKE++ include in this executable
#include "lu_reference.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

void print_lu_stats(const char* label, const SparsePattern& p) {
  const LuSymbolic nat = symbolic_lu(p, natural_order(p.n));
  const LuSymbolic md = symbolic_lu(p, minimum_degree_order(p));
  std::printf(
      "  %-8s nnz(J) %7d (%5.1f%%) | natural: nnz(LU) %7d, factor %10lld flops | "
      "min degree: nnz(LU) %7d, factor %10lld, solve %8lld flops\n",
      label, p.nnz(), 100. * p.nnz() / (double(p.n) * p.n), nat.lu.nnz(),
      static_cast<long long>(nat.factor_flops()), md.lu.nnz(),
      static_cast<long long>(md.factor_flops()), static_cast<long long>(md.solve_flops()));
}

void write_mtx(const std::string& path, const SparsePattern& p, const std::vector<double>& vals) {
  std::ofstream f(path);
  f << "%%MatrixMarket matrix coordinate real general\n"
    << p.n << ' ' << p.n << ' ' << p.nnz() << '\n';
  f.precision(17);
  for (int r = 0; r < p.n; ++r)
    for (int e = p.ptr[r]; e < p.ptr[r + 1]; ++e)
      f << r + 1 << ' ' << p.idx[e] + 1 << ' ' << vals[e] << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <kinetics-folder> [--states N] [--mtx DIR]\n", argv[0]);
    return 2;
  }
  int nstates = 4;
  std::string mtx_dir;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--states") && i + 1 < argc)
      nstates = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--mtx") && i + 1 < argc)
      mtx_dir = argv[++i];
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }

  boost::filesystem::path folder = argv[1];
  OpenSMOKE::CheckKineticsFolder(folder);
  boost::property_tree::ptree ptree;
  boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
  OpenSMOKE::ThermodynamicsMap_CHEMKIN thermo(ptree, false);
  OpenSMOKE::KineticsMap_CHEMKIN kin(thermo, ptree, false);
  const MechanismTables mt = tables_from_opensmoke(kin, ptree);
  const int ns = mt.ns, n = ns + 1;

  const SparsePattern exact = jacobian_pattern(mt, ThirdBody::Exact);
  const SparsePattern dropped = jacobian_pattern(mt, ThirdBody::Dropped);
  std::printf("jacobian_fd: %s, ns %d, nr %d, n %d\n",
              folder.parent_path().filename().string().c_str(), ns, mt.nr, n);
  print_lu_stats("exact", exact);
  print_lu_stats("dropped", dropped);

  const LuSymbolic s = symbolic_lu(exact, minimum_degree_order(exact));
  std::vector<double> P;
  const std::vector<double> y = physical_states(nstates, ns, P, 20261030);
  const double gammas[] = {1e-8, 1e-6, 1e-4};

  int failures = 0;
  const double probe_tol = 1e-12;
  long long probe_outside = 0, probe_seen = 0;
  double probe_worst = 0., fd_outside = 0.;
  double tb_only = 0., worst_pivot = 1e300, worst_resid = 0.;
  std::vector<double> J, Jp(exact.nnz());
  std::vector<double> dep;
  for (int st = 0; st < nstates; ++st) {
    const double* ys = &y[static_cast<std::size_t>(st) * n];
    double rho = 0., cp = 0.;
    mixture_rho_cp(thermo, ys[ns], P[st], ys, rho, cp);
    fd_jacobian(thermo, kin, Formulation::FixedMW, P[st], rho, cp, ys, J);
    dependence_probe(thermo, kin, mt, P[st], rho, cp, ys, dep);

    for (int k = 0; k < n; ++k) {
      double rowmax = 0.;
      for (int m = 0; m < ns; ++m)
        rowmax = std::max(rowmax, std::abs(J[k * n + m]));
      for (int m = 0; m < n; ++m) {
        const double v = J[k * n + m];
        const int e = exact.find(k, m);
        const double d = dep[k * n + m];
        if (e < 0)
          probe_worst = std::max(probe_worst, d);
        if (e < 0 && d > probe_tol && ++probe_outside <= 5)
          std::printf("  dependence outside the pattern: state %d, row %d, column %d: %.2e\n", st,
                      k, m, d);
        if (e >= 0)
          probe_seen += (d > probe_tol);
        if (e < 0) {
          if (rowmax > 0.)
            fd_outside = std::max(fd_outside, std::abs(v) / rowmax);
          continue;
        }
        Jp[e] = v;
        if (m < ns && rowmax > 0. && dropped.find(k, m) < 0)
          tb_only = std::max(tb_only, std::abs(v) / rowmax);
      }
    }

    // (I - gamma J) x = b: fixed-pattern LU without pivoting vs Eigen.
    for (double gamma : gammas) {
      std::vector<double> a = assemble_newton(exact, s, Jp.data(), gamma);
      worst_pivot = std::min(worst_pivot, lu_factor_reference(s, a));
      Eigen::MatrixXd M = Eigen::MatrixXd::Identity(n, n);
      for (int r = 0; r < n; ++r)
        for (int e = exact.ptr[r]; e < exact.ptr[r + 1]; ++e)
          M(r, exact.idx[e]) -= gamma * Jp[e];
      Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1., 2.);
      std::vector<double> bv(b.data(), b.data() + n);
      const std::vector<double> xv = lu_solve_reference(s, a, bv);
      const Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(xv.data(), n);
      const Eigen::VectorXd xe = M.partialPivLu().solve(b);
      const double norm = M.lpNorm<Eigen::Infinity>();
      const double resid =
          (M * x - b).lpNorm<Eigen::Infinity>() / (norm * x.lpNorm<Eigen::Infinity>());
      const double resid_e =
          (M * xe - b).lpNorm<Eigen::Infinity>() / (norm * xe.lpNorm<Eigen::Infinity>());
      worst_resid = std::max(worst_resid, resid);
      if (!(resid <= 1e-10)) {
        std::printf("  FAIL state %d gamma %.0e: residual %.2e without pivoting, %.2e with Eigen\n",
                    st, gamma, resid, resid_e);
        ++failures;
      }
    }
  }
  if (probe_outside)
    ++failures;
  std::printf(
      "  %d states: %lld dependences outside the pattern (must be 0; largest change outside "
      "%.1e of its scale); probe sees %.1f%% of the pattern entries\n",
      nstates, probe_outside, probe_worst,
      100. * probe_seen / (static_cast<double>(exact.nnz()) * nstates));
  std::printf("  largest FD entry outside the pattern / largest species entry of its row: %.1e\n",
              fd_outside);
  std::printf("  largest third-body-only entry / largest species entry of its row: %.2e\n",
              tb_only);
  std::printf(
      "  I - gamma J, gamma %.0e..%.0e s, no pivoting: smallest |u_ii| / row max %.2e, "
      "worst relative residual %.2e\n",
      gammas[0], gammas[2], worst_pivot, worst_resid);

  if (!mtx_dir.empty()) {
    const double* ys = &y[0];
    double rho = 0., cp = 0.;
    mixture_rho_cp(thermo, ys[ns], P[0], ys, rho, cp);
    fd_jacobian(thermo, kin, Formulation::FixedMW, P[0], rho, cp, ys, J);
    std::vector<double> m(exact.nnz());
    for (int r = 0; r < n; ++r)
      for (int e = exact.ptr[r]; e < exact.ptr[r + 1]; ++e)
        m[e] = (exact.idx[e] == r ? 1. : 0.) - 1e-6 * J[r * n + exact.idx[e]];
    const std::string base = mtx_dir + "/" + folder.parent_path().filename().string();
    write_mtx(base + ".mtx", exact, m);
    std::ofstream f(base + ".order");
    f << s.lu.nnz() << '\n' << s.factor_flops() << '\n';
    for (int v : s.perm)
      f << v << '\n';
    std::printf("  wrote %s.mtx and %s.order\n", base.c_str(), base.c_str());
  }

  if (failures) {
    std::printf("jacobian_fd: FAILED\n");
    return 1;
  }
  std::printf("jacobian_fd: passed\n");
  return 0;
}
