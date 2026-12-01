// M4.3: the C API on a reference dataset (docs/capi.md). Links libcusmoke_c
// only, through the public header: what a CFD code sees.
//
//   test_capi_dataset <kinetics-folder> <dataset> [--max E] [--rtol R]
//                     [--atol-Y A] [--atol-T A] [--warp 0|1] [--lanes G]
//                     [--props-tol X] [--same FILE] [--null-props 1]
//
// Integrates the dataset's y0 over its dt with its P, rho and cp, at the
// tolerances given (default those of test_rosw_batch: 1e-7, 1e-12, 1e-6 K),
// and compares the end states with its y1 in tolerance units
// (print_comparison, batch_dataset.h). Fails if a cell fails, if the largest
// error exceeds --max (default 10), or if cusmoke_mixture_properties differs
// from the dataset's rho or cp by more than --props-tol (relative, default
// 1e-10; the datasets take them from OpenSMOKE++). --same FILE: the end
// states must equal FILE's y1 bit for bit (e.g. test_rosw_batch --out on the
// same dataset and options). --null-props 1 passes rho = cp = NULL instead of
// the dataset's (the values of cusmoke_mixture_properties).
#include "cusmoke/cusmoke.h"

#include "batch_dataset.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3 || argc % 2 == 0) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> <dataset> [--max E] [--rtol R] [--atol-Y A] "
                 "[--atol-T A]\n       [--warp 0|1] [--lanes G] [--props-tol X] [--same FILE] "
                 "[--null-props 1]\n",
                 argv[0]);
    return 2;
  }
  cusmoke_options opt = cusmoke_default_options();
  double max_units = 10., props_tol = 1e-10;
  std::string same;
  bool null_props = false;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    const char* v = argv[i + 1];
    if (a == "--max")
      max_units = std::atof(v);
    else if (a == "--rtol")
      opt.rtol = std::atof(v);
    else if (a == "--atol-Y")
      opt.atol_Y = std::atof(v);
    else if (a == "--atol-T")
      opt.atol_T = std::atof(v);
    else if (a == "--warp")
      opt.warp_per_state = std::atoi(v);
    else if (a == "--lanes")
      opt.lanes_per_state = std::atoi(v);
    else if (a == "--props-tol")
      props_tol = std::atof(v);
    else if (a == "--same")
      same = v;
    else if (a == "--null-props")
      null_props = std::atoi(v) != 0;
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }

  try {
    const BatchDataset d = read_dataset(argv[2]);
    opt.variable_properties = d.variable_properties ? 1 : 0;  // the dataset's physics
    opt.radiation_T_env = d.radiation_T_env;
    cusmoke_t h = nullptr;
    if (cusmoke_init(argv[1], &opt, &h) != CUSMOKE_SUCCESS) {
      std::printf("FAIL cusmoke_init: %s\n", cusmoke_last_error());
      return 1;
    }
    bool ok = true;
    const int ns = cusmoke_num_species(h);
    bool names = ns == d.ns;
    for (int k = 0; names && k < ns; ++k)
      names = d.species[k] == cusmoke_species_name(h, k);
    if (!names) {
      std::printf("FAIL the dataset's species are not the mechanism's\n");
      cusmoke_free(h);
      return 1;
    }

    // rho and cp from the C API against the dataset's.
    std::vector<double> rho(d.n), cp(d.n);
    if (cusmoke_mixture_properties(h, d.n, d.y0.data(), d.P.data(), rho.data(), cp.data())
        != CUSMOKE_SUCCESS) {
      std::printf("FAIL cusmoke_mixture_properties: %s\n", cusmoke_last_error());
      cusmoke_free(h);
      return 1;
    }
    double e_rho = 0., e_cp = 0.;
    for (int s = 0; s < d.n; ++s) {
      e_rho = std::max(e_rho, std::abs(rho[s] - d.rho[s]) / d.rho[s]);
      e_cp = std::max(e_cp, std::abs(cp[s] - d.cp[s]) / d.cp[s]);
    }
    std::printf("cusmoke_mixture_properties against the dataset: rho %.2e, cp %.2e (limit %.1e)\n",
                e_rho, e_cp, props_tol);
    if (!(e_rho <= props_tol && e_cp <= props_tol))
      ok = false;

    std::vector<double> y = d.y0;
    std::vector<int> status(d.n);
    cusmoke_stats st;
    const double* rho_in = null_props ? nullptr : d.rho.data();
    const double* cp_in = null_props ? nullptr : d.cp.data();
    if (cusmoke_integrate(h, d.n, d.dt, y.data(), d.P.data(), rho_in, cp_in, nullptr,
                          status.data(), &st)
        != CUSMOKE_SUCCESS) {
      std::printf("FAIL cusmoke_integrate: %s\n", cusmoke_last_error());
      cusmoke_free(h);
      return 1;
    }
    std::printf(
        "cusmoke_integrate: %d cells, %d species, dt %.3e s, rho and cp %s; %d failed, %lld "
        "steps (max %d), %lld rejected, %lld Jacobians; %.3f s (solve %.3f, transfers %.4f, "
        "host %.4f)\n",
        d.n, ns, d.dt, null_props ? "from the states" : "of the dataset", st.failed, st.steps,
        st.max_cell_steps, st.rejected, st.jacobians, st.seconds, st.seconds_solve,
        st.seconds_transfer, st.seconds_host);
    for (int s = 0; s < d.n; ++s)
      if (status[s] != CUSMOKE_CELL_SUCCESS) {
        std::printf("FAIL cell %d: status %d\n", s, status[s]);
        ok = false;
      }

    const Tolerances tol{opt.rtol, opt.atol_Y, opt.atol_T};
    const double emax = print_comparison(d, y, tol);
    std::printf("largest error %.3e tolerance units, limit %.3e\n", emax, max_units);
    if (!(emax <= max_units))
      ok = false;

    if (!same.empty()) {
      const BatchDataset o = read_dataset(same);
      const bool eq = o.y1.size() == y.size()
                      && std::memcmp(o.y1.data(), y.data(), sizeof(double) * y.size()) == 0;
      std::size_t diff = 0;
      if (o.y1.size() == y.size())
        for (std::size_t i = 0; i < y.size(); ++i)
          diff += std::memcmp(&o.y1[i], &y[i], sizeof(double)) != 0;
      std::printf("against %s: %s (%zu of %zu values differ)\n", same.c_str(),
                  eq ? "bit for bit" : "DIFFERENT", diff, y.size());
      ok = ok && eq;
    }
    cusmoke_free(h);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
  }
}
