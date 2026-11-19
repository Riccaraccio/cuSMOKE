// Option A's warp-per-state kernels (WarpBatch, src/WarpBatch.cuh) against
// the thread-per-state ones on the same states:
//
//   test_warp_batch <kinetics-folder> [--states N] [--dataset FILE] [--lanes 8|16|32]
//                   [--tol X] [--time R --n N]
//
// States: N physical states (default 64, physical_states in fd_jacobian.h) or
// the initial states of a reference dataset. For each lanes value (default
// all three), checks:
//   RHS        every component within tol of batch_rhs, scaled by its gross
//              rate (wdot_k: sum_r |nu_kr| (|fwd_r| + |bwd_r|), as
//              test_reactor_rhs; dT/dt: the same for Q, opensmoke_reference.h)
//   radiation  with Radiation on (T_env 300 K): dT/dt within tol of
//              device_batch_reactor_rhs with it on (scale: Q's plus |Q_rad|),
//              the species rows bit for bit those without radiation, and
//              Q_rad nonzero on some state
//   J          every entry within tol of batch_jacobian, scaled by the largest
//              |J| of its row
//   LU         M = I - gamma J (gamma 1e-8, 1e-6, 1e-4 s), x = M^{-1} b: the
//              backward error max_i |(M x - b)_i| / max_i (sum_j |M_ij x_j| +
//              |b_i|) of the warp solve at most 10 times the thread solve's
//              (batch_lu_factor + batch_lu_solve), or 4 (ns+1) u (u = 2^-53,
//              the order of the LU's backward-error bound); the same pivot
//              flags; lu_solve in place (x = b) bit for bit out of place. The
//              same bound and flags for the fused setups (WarpBatch::lu_setup,
//              batch_lu_setup: I - gamma J assembled in the factor kernel,
//              not bit for bit the elementwise M, which nvcc contracts to an
//              FMA on the diagonal). The
//              forward difference |x_w - x_t| is printed, not checked: the two
//              LUs round differently (pivot reciprocals, the order of the
//              backward pass), and a stiff M amplifies that (1e-8 relative on
//              GRI at gamma 1e-4, with both backward errors near 1e-13).
//              The floor in (ns+1) u: the largest backward error over a few
//              dozen states is a matter of luck for either solve. On CRECK 621
//              (ns+1 = 622, 4 (ns+1) u = 2.8e-13) the warp reached 1.55e-13
//              on 64 states where the thread solve reached 1.43e-14, and the
//              thread solve itself reached 1.58e-13 on 256 states (2026-11-18).
// RHS and J differ by rounding only (summation order, atomics): tol 1e-10 by
// default.
//
// --time R: also times both sides, R calls each (warp_batch_eval.h), on --n N
// states (the states above repeated), and prints ms per call.
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable (CLAUDE.md).
#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "Radiation.h"
#include "ThermoView.cuh"
#include "batch_dataset.h"
#include "fd_jacobian.h"  // the only OpenSMOKE++ include in this executable
#include "opensmoke/RadiationFromOpenSMOKE.h"
#include "warp_batch_eval.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> [--states N] [--dataset FILE] [--lanes 8|16|32] "
                 "[--tol X] [--time R --n N]\n",
                 argv[0]);
    return 2;
  }
  int nstates = 64, reps = 0, ntime = 0;
  double tol = 1e-10;
  std::vector<int> lanes = {8, 16, 32};
  std::string dataset;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--states") && i + 1 < argc)
      nstates = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--dataset") && i + 1 < argc)
      dataset = argv[++i];
    else if (!std::strcmp(argv[i], "--lanes") && i + 1 < argc)
      lanes = {std::atoi(argv[++i])};
    else if (!std::strcmp(argv[i], "--tol") && i + 1 < argc)
      tol = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--time") && i + 1 < argc)
      reps = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--n") && i + 1 < argc)
      ntime = std::atoi(argv[++i]);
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
  const Radiation rad = radiation_from_opensmoke(ptree, 300.);
  const int nnz = jp.nnz();

  std::vector<double> y, P, rho, cp;
  if (!dataset.empty()) {
    const BatchDataset d = read_dataset(dataset);
    if (d.ns != ns) {
      std::fprintf(stderr, "%s has ns = %d, the mechanism %d\n", dataset.c_str(), d.ns, ns);
      return 1;
    }
    nstates = std::min(nstates, d.n);
    y.assign(d.y0.begin(), d.y0.begin() + static_cast<std::size_t>(nstates) * N);
    P.assign(d.P.begin(), d.P.begin() + nstates);
    rho.assign(d.rho.begin(), d.rho.begin() + nstates);
    cp.assign(d.cp.begin(), d.cp.begin() + nstates);
  } else {
    y = physical_states(nstates, ns, P, 20261117);
    rho.resize(nstates);
    cp.resize(nstates);
    for (int s = 0; s < nstates; ++s)
      mixture_rho_cp(thermoMap, y[s * N + ns], P[s], &y[s * N], rho[s], cp[s]);
  }
  std::vector<double> b(y.size());
  for (std::size_t i = 0; i < b.size(); ++i)
    b[i] = std::sin(1.0 + static_cast<double>(i));  // any fixed right-hand side

  // Gross scales of every state (OpenSMOKE++, at Y clipped to [0, 1] and T
  // clamped as the RHS sees them).
  std::vector<std::vector<double>> wscale(nstates);
  std::vector<double> qscale(nstates);
  for (int s = 0; s < nstates; ++s) {
    const double* ys = &y[static_cast<std::size_t>(s) * N];
    std::vector<double> Yc(ys, ys + ns);
    for (double& v : Yc)
      v = std::min(std::max(v, 0.), 1.);
    const double T = std::min(std::max(ys[ns], 200.), 5000.);
    Reference ref(ns, mt.nr);
    reference(thermoMap, kineticsMap, T, P[s], Yc.data(), ref);
    wdot_scales(mt, ref, wscale[s]);
    qscale[s] = heat_release_scale(wscale[s], ref, T);
  }

  int radiating = 0;
  for (int i = 0; i < rad_species_count; ++i)
    radiating += rad.index[i] >= 0;
  std::printf("warp_batch: %s, ns %d, nnz(J) %d, nnz(L+U) %d, %d states%s%s, %d radiating "
              "species, tol %.1e\n",
              folder.parent_path().filename().string().c_str(), ns, nnz, sym.lu.nnz(), nstates,
              dataset.empty() ? "" : " from ", dataset.c_str(), radiating, tol);

  bool pass = true;
  auto check = [&](const char* what, double err, double limit) {
    const bool ok = err <= limit;  // false for NaN
    std::printf("  %-34s max %.2e  %s\n", what, err, ok ? "ok" : "FAIL");
    pass &= ok;
  };

  for (const int G : lanes) {
    std::printf(" lanes %d\n", G);
    double e_f = 0., e_T = 0., e_rad = 0., e_J = 0.;
    bool rows_same = true, any_rad = false;
    WarpEval r;
    for (const double gamma : {1e-8, 1e-6, 1e-4}) {
      try {
        r = eval_warp_batch(mech.view(), thermo.view(), jp, sched.view(), G, y, P, rho, cp, rad,
                            gamma, b);
      } catch (const std::invalid_argument& e) {
        std::printf("  skipped: %s\n", e.what());
        break;
      }
      if (gamma == 1e-8) {
        for (int s = 0; s < nstates; ++s) {
          const std::size_t o = static_cast<std::size_t>(s) * N;
          for (int k = 0; k < ns; ++k)
            e_f = std::max(e_f, scaled_error(r.f_w[o + k], r.f_t[o + k],
                                             wscale[s][k] * tt.MW[k] / rho[s]));
          e_T = std::max(e_T, scaled_error(r.f_w[o + ns], r.f_t[o + ns],
                                           qscale[s] / (rho[s] * cp[s])));
          const double qrad = std::abs(r.fr_t[o + ns] - r.f_t[o + ns]) * rho[s] * cp[s];
          any_rad |= qrad > 0.;
          e_rad = std::max(e_rad, scaled_error(r.fr_w[o + ns], r.fr_t[o + ns],
                                               (qscale[s] + qrad) / (rho[s] * cp[s])));
          rows_same &= std::memcmp(&r.fr_w[o], &r.f_w[o], sizeof(double) * ns) == 0;
          for (int i = 0; i < N; ++i) {
            const std::size_t j0 = static_cast<std::size_t>(s) * nnz;
            double rmax = 0., dmax = 0.;
            for (int e = jp.ptr[i]; e < jp.ptr[i + 1]; ++e) {
              rmax = std::max(rmax, std::abs(r.J_t[j0 + e]));
              dmax = std::max(dmax, std::abs(r.J_w[j0 + e] - r.J_t[j0 + e]));
              if (std::isnan(r.J_w[j0 + e]) != std::isnan(r.J_t[j0 + e]))
                dmax = INFINITY;
            }
            e_J = std::max(e_J, scaled_error(dmax, 0., rmax));
          }
        }
        check("RHS, species (gross scale)", e_f, tol);
        check("RHS, T (gross scale)", e_T, tol);
        check("RHS with radiation, T", e_rad, tol);
        check("radiation leaves species rows as they are", rows_same ? 0. : INFINITY, 0.);
        check("radiation changes dT/dt on some state", any_rad ? 0. : INFINITY, 0.);
        check("J (largest |J| of the row)", e_J, tol);
      }
      // Backward error of x for M x = b, by rows: max_i |(M x - b)_i| / max_i
      // (sum_j |M_ij x_j| + |b_i|), the residual summed in long double.
      auto backward = [&](const std::vector<double>& x, int s) {
        const std::size_t o = static_cast<std::size_t>(s) * N;
        const std::size_t j0 = static_cast<std::size_t>(s) * nnz;
        double rmax = 0., smax = 0.;
        for (int i = 0; i < N; ++i) {
          long double res = -b[o + i];
          double sum = std::abs(b[o + i]);
          for (int e = jp.ptr[i]; e < jp.ptr[i + 1]; ++e) {
            const int j = jp.idx[e];
            const double Mij = -gamma * r.J_t[j0 + e] + (j == i ? 1. : 0.);
            res += static_cast<long double>(Mij) * x[o + j];
            sum += std::abs(Mij * x[o + j]);
          }
          rmax = std::max(rmax, static_cast<double>(std::abs(res)));
          smax = std::max(smax, sum);
        }
        return std::isnan(rmax) ? INFINITY : rmax / smax;
      };
      double e_x = 0., be_t = 0., be_w = 0., be_fw = 0., be_ft = 0.;
      int flags = 0, failed = 0;
      for (int s = 0; s < nstates; ++s) {
        flags += r.ok_t[s] != r.ok_w[s];
        flags += (r.ok_fw[s] != r.ok_w[s]) + (r.ok_ft[s] != r.ok_t[s]);
        failed += !r.ok_t[s];
        if (!r.ok_t[s])
          continue;
        const std::size_t o = static_cast<std::size_t>(s) * N;
        double xmax = 0., dmax = 0.;
        for (int i = 0; i < N; ++i) {
          xmax = std::max(xmax, std::abs(r.x_t[o + i]));
          dmax = std::max(dmax, std::abs(r.x_w[o + i] - r.x_t[o + i]));
          if (std::isnan(r.x_w[o + i]))
            dmax = INFINITY;
        }
        e_x = std::max(e_x, scaled_error(dmax, 0., xmax));
        be_t = std::max(be_t, backward(r.x_t, s));
        be_w = std::max(be_w, backward(r.x_w, s));
        be_fw = std::max(be_fw, backward(r.x_fw, s));
        be_ft = std::max(be_ft, backward(r.x_ft, s));
      }
      std::printf("  LU solve, gamma %.0e (%d singular): |x_w - x_t| / max|x_t| %.2e "
                  "(information), backward error thread %.2e\n",
                  gamma, failed, e_x, be_t);
      check("  backward error, warp", be_w, std::max(10 * be_t, 4. * N * (DBL_EPSILON / 2)));
      check("  pivot flags differ", flags, 0);
      check("  in place = out of place", r.in_place_same ? 0. : INFINITY, 0.);
      check("  backward error, fused setup, warp", be_fw,
            std::max(10 * be_t, 4. * N * (DBL_EPSILON / 2)));
      check("  backward error, fused setup, thread", be_ft,
            std::max(10 * be_t, 4. * N * (DBL_EPSILON / 2)));
    }
  }

  if (reps > 0) {
    const int n = std::max(ntime, nstates);
    std::vector<double> yt(static_cast<std::size_t>(n) * N), Pt(n), rhot(n), cpt(n);
    for (int s = 0; s < n; ++s) {
      const int src = s % nstates;
      std::copy(&y[static_cast<std::size_t>(src) * N], &y[static_cast<std::size_t>(src) * N] + N,
                &yt[static_cast<std::size_t>(s) * N]);
      Pt[s] = P[src];
      rhot[s] = rho[src];
      cpt[s] = cp[src];
    }
    std::printf(" times, %d states, ms per call (mean of %d), thread / warp:\n", n, reps);
    std::printf("  %-6s %18s %18s %18s %18s\n", "lanes", "RHS", "J", "LU factor", "LU solve");
    for (const int G : lanes) {
      try {
        const WarpTimes t = time_warp_batch(mech.view(), thermo.view(), jp, sched.view(), G, yt,
                                            Pt, rhot, cpt, 1e-6, reps);
        std::printf("  %-6d %8.3f / %7.3f %8.3f / %7.3f %8.3f / %7.3f %8.3f / %7.3f\n", G,
                    t.rhs[0], t.rhs[1], t.jac[0], t.jac[1], t.fac[0], t.fac[1], t.sol[0],
                    t.sol[1]);
      } catch (const std::invalid_argument& e) {
        std::printf("  %-6d skipped: %s\n", G, e.what());
      }
    }
  }

  std::printf("%s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
