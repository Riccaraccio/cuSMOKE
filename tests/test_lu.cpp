// M3.5: the device LU of the batch-reactor Newton matrix M = I - gamma J
// (no pivoting, minimum-degree order, the schedule of LuSymbolic) against the
// same LU on the CPU (lu_reference.h) and a dense solve.
//
//   test_lu <kinetics-folder> [--states N] [--dataset FILE] [--tol X] [--check-the-check]
//
// J comes from the device (batch_jacobian) at N physical states (default 8,
// physical_states in fd_jacobian.h) or at the initial states of a reference
// dataset; both LUs factor the same J. For gamma = 1e-8, 1e-6, 1e-4 s and a
// random right-hand side b per state:
//   pass/fail  no NaN in the factors or x, no state flagged by
//              batch_lu_setup's pivot check, and the relative residual
//              |M x - b| / (|M| |x|) (infinity norms, M dense) <= tol (1e-12)
//   reported   the factors against the CPU LU (|a - a_ref| / row max of
//              |a_ref|), x against the CPU solve, and the smallest pivot
//              relative to its row: the pivot check docs/jacobian.md asks for
// --check-the-check replaces the device LU by two CPU variants and expects
// the first to pass and the second to fail: the schedule with fused
// multiply-adds (what nvcc emits for a -= l*u), and the schedule with the last
// update of every row skipped (a plausible indexing bug).
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable; the GPU side lives in lu_eval.cu.
#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "batch_dataset.h"
#include "fd_jacobian.h"  // the only OpenSMOKE++ include in this executable
#include "lu_eval.h"
#include "lu_reference.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

enum class Variant { Fma, SkipLastUpdate };

// lu_factor_reference with a fused update, or with the last update of each
// row skipped; then lu_solve_reference's loops with fused updates.
void cpu_variant(const LuSymbolic& s, Variant v, std::vector<double>& a,
                 const std::vector<double>& b, std::vector<double>& x) {
  for (int i = 0; i < s.n; ++i) {
    int last = -1;
    if (v == Variant::SkipLastUpdate)
      for (int p = s.lu.ptr[i]; p < s.diag[i]; ++p)
        if (s.upd_ptr[p + 1] > s.upd_ptr[p])
          last = s.upd_ptr[p + 1] - 1;
    for (int p = s.lu.ptr[i]; p < s.diag[i]; ++p) {
      const int k = s.lu.idx[p];
      a[p] /= a[s.diag[k]];
      for (int u = s.upd_ptr[p]; u < s.upd_ptr[p + 1]; ++u) {
        if (u == last)
          continue;
        const double ukj = a[s.diag[k] + 1 + (u - s.upd_ptr[p])];
        a[s.upd_dst[u]] = std::fma(-a[p], ukj, a[s.upd_dst[u]]);
      }
    }
  }
  std::vector<double> z(s.n);
  for (int i = 0; i < s.n; ++i) {
    double w = b[s.perm[i]];
    for (int p = s.lu.ptr[i]; p < s.diag[i]; ++p)
      w = std::fma(-a[p], z[s.lu.idx[p]], w);
    z[i] = w;
  }
  for (int i = s.n - 1; i >= 0; --i) {
    double w = z[i];
    for (int p = s.diag[i] + 1; p < s.lu.ptr[i + 1]; ++p)
      w = std::fma(-a[p], z[s.lu.idx[p]], w);
    z[i] = w / a[s.diag[i]];
  }
  x.resize(s.n);
  for (int i = 0; i < s.n; ++i)
    x[s.perm[i]] = z[i];
}

struct Worst {
  double resid = 0., factor = 0., x = 0., pivot = 1e300;
  long long nan = 0, bad_pivot = 0;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> [--states N] [--dataset FILE] [--tol X] "
                 "[--check-the-check]\n",
                 argv[0]);
    return 2;
  }
  int nstates = 8;
  double tol = 1e-12;
  bool check = false;
  std::string dataset;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--states") && i + 1 < argc)
      nstates = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--dataset") && i + 1 < argc)
      dataset = argv[++i];
    else if (!std::strcmp(argv[i], "--tol") && i + 1 < argc)
      tol = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--check-the-check"))
      check = true;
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
  const int ns = mt.ns, N = ns + 1;
  const SparsePattern jp = jacobian_pattern(mt, ThirdBody::Exact);
  const LuSymbolic sym = symbolic_lu(jp, minimum_degree_order(jp));
  const LuSchedule sched(sym);
  const int nnz_j = jp.nnz(), nnz_lu = sym.lu.nnz();

  std::vector<double> y, P, rho, cp;
  if (!dataset.empty()) {
    const BatchDataset d = read_dataset(dataset);
    if (d.ns != ns) {
      std::fprintf(stderr, "%s has ns = %d, the mechanism %d\n", dataset.c_str(), d.ns, ns);
      return 2;
    }
    nstates = std::min(nstates, d.n);
    y.assign(d.y0.begin(), d.y0.begin() + static_cast<std::size_t>(nstates) * N);
    P.assign(d.P.begin(), d.P.begin() + nstates);
    rho.assign(d.rho.begin(), d.rho.begin() + nstates);
    cp.assign(d.cp.begin(), d.cp.begin() + nstates);
  } else {
    y = physical_states(nstates, ns, P, 20261030);
    rho.resize(nstates);
    cp.resize(nstates);
    for (int s = 0; s < nstates; ++s)
      mixture_rho_cp(thermoMap, y[s * N + ns], P[s], &y[s * N], rho[s], cp[s]);
  }
  std::vector<double> b(y.size());
  {
    std::mt19937_64 rng(1650);
    std::uniform_real_distribution<double> u(-1., 1.);
    for (double& v : b)
      v = u(rng);
  }
  std::printf(
      "lu: %s, n %d, nnz(J) %d, nnz(L+U) %d, schedule %.1f MB on the device, %d states%s%s\n",
      folder.parent_path().filename().string().c_str(), N, nnz_j, nnz_lu, sched.bytes() / 1e6,
      nstates, dataset.empty() ? "" : " from ", dataset.c_str());

  const double gammas[] = {1e-8, 1e-6, 1e-4};
  const Variant variants[] = {Variant::Fma, Variant::SkipLastUpdate};
  const char* names[] = {"device", "CPU with FMA", "CPU skipping the last update of each row"};
  const int runs = check ? 2 : 1;
  bool failed[2] = {false, false};

  for (int run = 0; run < runs; ++run) {
    const char* who = check ? names[1 + run] : names[0];
    for (double gamma : gammas) {
      const LuEval ev =
          eval_lu(mech.view(), thermo.view(), jp, sched.view(), y, P, rho, cp, gamma, b);
      Worst w;
      for (int s = 0; s < nstates; ++s) {
        const double* Js = &ev.J[static_cast<std::size_t>(s) * nnz_j];
        const std::vector<double> bs(b.begin() + s * N, b.begin() + (s + 1) * N);

        std::vector<double> a_ref = assemble_newton(jp, sym, Js, gamma);
        w.pivot = std::min(w.pivot, lu_factor_reference(sym, a_ref));
        const std::vector<double> x_ref = lu_solve_reference(sym, a_ref, bs);
        std::vector<double> rowmax(N, 0.);  // of the factors, for the factor error
        for (int i = 0; i < N; ++i)
          for (int p = sym.lu.ptr[i]; p < sym.lu.ptr[i + 1]; ++p)
            rowmax[i] = std::max(rowmax[i], std::abs(a_ref[p]));

        std::vector<double> a, x;
        if (check) {
          a = assemble_newton(jp, sym, Js, gamma);
          cpu_variant(sym, variants[run], a, bs, x);
        } else {
          a.assign(ev.lu.begin() + static_cast<std::size_t>(s) * nnz_lu,
                   ev.lu.begin() + static_cast<std::size_t>(s + 1) * nnz_lu);
          x.assign(ev.x.begin() + s * N, ev.x.begin() + (s + 1) * N);
          w.bad_pivot += (ev.pivot_ok[s] == 0);
        }

        for (int i = 0; i < N; ++i)
          for (int p = sym.lu.ptr[i]; p < sym.lu.ptr[i + 1]; ++p) {
            if (std::isnan(a[p])) {
              ++w.nan;
              continue;
            }
            if (rowmax[i] > 0.)
              w.factor = std::max(w.factor, std::abs(a[p] - a_ref[p]) / rowmax[i]);
          }

        Eigen::MatrixXd M = Eigen::MatrixXd::Identity(N, N);
        for (int r = 0; r < N; ++r)
          for (int e = jp.ptr[r]; e < jp.ptr[r + 1]; ++e)
            M(r, jp.idx[e]) -= gamma * Js[e];
        const Eigen::Map<const Eigen::VectorXd> xv(x.data(), N), bv(bs.data(), N),
            xr(x_ref.data(), N);
        if (!xv.allFinite()) {
          ++w.nan;
          continue;
        }
        const double resid = (M * xv - bv).lpNorm<Eigen::Infinity>()
                             / (M.lpNorm<Eigen::Infinity>() * xv.lpNorm<Eigen::Infinity>());
        w.resid = std::max(w.resid, resid);
        w.x = std::max(w.x, (xv - xr).lpNorm<Eigen::Infinity>() / xr.lpNorm<Eigen::Infinity>());
      }
      const bool bad = w.nan > 0 || w.bad_pivot > 0 || w.resid > tol;
      failed[run] |= bad;
      std::printf(
          "  %s, gamma %.0e: residual %.2e (tol %.0e), factors vs CPU %.2e, x vs CPU %.2e, "
          "%lld NaN, %lld flagged pivots, smallest pivot / row max %.2e%s\n",
          who, gamma, w.resid, tol, w.factor, w.x, w.nan, w.bad_pivot, w.pivot,
          bad ? "  FAIL" : "");
    }
  }

  if (check) {
    const bool ok = !failed[0] && failed[1];
    std::printf("lu: check of the check %s (FMA variant %s, skipped update %s)\n",
                ok ? "passed" : "FAILED", failed[0] ? "fails" : "passes",
                failed[1] ? "fails" : "passes");
    return ok ? 0 : 1;
  }
  std::printf("lu: %s\n", failed[0] ? "FAILED" : "passed");
  return failed[0] ? 1 : 0;
}
