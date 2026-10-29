// M3.3: option A (cvode_batch, src/CvodeBatch.h) against the M3.2 CPU
// reference. Integrates the initial states of a make_reference dataset with
// one CVODE over the batch on the GPU, and reports the error of every state
// in units of the GPU tolerance (batch_dataset.h), plus CVODE's counters.
//
//   test_cvode_batch <kinetics-folder> <reference> [--rtol R] [--atol-Y A]
//                    [--atol-T A] [--max E] [--out FILE]
//
// Default tolerances: CvodeTolerances. Fails if some state's error exceeds
// --max tolerance units (default 10; CMake passes a limit per batch, since
// near ignition the global error of any integrator is far above its local
// tolerance: docs/reference.md). --out writes the GPU end states as a
// dataset, for compare_batch.
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable (CLAUDE.md).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "CvodeBatch.h"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "batch_dataset.h"
#include "opensmoke/MechanismFromOpenSMOKE.h"   // the only OpenSMOKE++ include in this executable
#include "opensmoke/ThermoFromOpenSMOKE.h"

int main(int argc, char** argv) {
  if (argc < 3 || argc % 2 == 0) {
    std::fprintf(stderr, "usage: %s <kinetics-folder> <reference> [--rtol R] [--atol-Y A] "
                 "[--atol-T A] [--max E] [--out FILE]\n", argv[0]);
    return 2;
  }
  CvodeTolerances tol;
  double max_units = 10.;
  std::string out;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--rtol") tol.rtol = std::atof(v.c_str());
    else if (a == "--atol-Y") tol.atol_Y = std::atof(v.c_str());
    else if (a == "--atol-T") tol.atol_T = std::atof(v.c_str());
    else if (a == "--max") max_units = std::atof(v.c_str());
    else if (a == "--out") out = v;
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }

  try {
    boost::filesystem::path path_kinetics_input = argv[1];
    OpenSMOKE::CheckKineticsFolder(path_kinetics_input);
    boost::property_tree::ptree ptree;
    boost::property_tree::read_xml((path_kinetics_input / "kinetics.xml").string(), ptree);
    OpenSMOKE::ThermodynamicsMap_CHEMKIN thermodynamicsMap(ptree, false);
    OpenSMOKE::KineticsMap_CHEMKIN kineticsMap(thermodynamicsMap, ptree, false);
    Mechanism mech(tables_from_opensmoke(kineticsMap, ptree));
    Thermo thermo(thermo_tables_from_opensmoke(ptree));

    const BatchDataset ref = read_dataset(argv[2]);
    if (ref.ns != static_cast<int>(thermodynamicsMap.NumberOfSpecies()) ||
        ref.species != thermodynamicsMap.NamesOfSpecies())
      throw std::runtime_error(std::string(argv[2]) + ": species differ from the mechanism's");
    std::printf("cvode_batch: %s, batch %s, %d states, ns = %d, dt = %g s\n",
                ref.mechanism.c_str(), ref.batch.c_str(), ref.n, ref.ns, ref.dt);

    std::vector<double> y = ref.y0;
    const auto t0 = std::chrono::steady_clock::now();
    const CvodeStats st = cvode_batch(mech.view(), thermo.view(), ref.n, ref.dt, y.data(),
                                      ref.P.data(), ref.rho.data(), ref.cp.data(), tol);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("cvode_batch: %.3f s wall (setup, transfers and integration)\n"
                "  steps %ld, RHS evals %ld (+ %ld for Jacobian-vector products = %ld "
                "batch_rhs launches)\n"
                "  Newton iters %ld, linear iters %ld, error test fails %ld, Newton fails %ld, "
                "linear fails %ld\n", std::chrono::duration<double>(t1 - t0).count(), st.steps,
                st.rhs_evals, st.lin_rhs_evals, st.rhs_evals + st.lin_rhs_evals,
                st.newton_iters, st.linear_iters, st.error_test_fails, st.newton_fails,
                st.linear_fails);

    const Tolerances t{tol.rtol, tol.atol_Y, tol.atol_T};
    const double emax = print_comparison(ref, y, t);

    if (!out.empty()) {
      BatchDataset res = ref;
      res.y1 = y;
      res.tol = t;
      res.integrator = "cuSMOKE cvode_batch (option A, GPU, SPGMR)";
      res.steps.assign(res.n, st.steps);   // one step sequence for the whole batch
      write_dataset(out, res);
      std::printf("cvode_batch: wrote %s\n", out.c_str());
    }
    if (!(emax <= max_units)) {
      std::fprintf(stderr, "cvode_batch: FAILED (max error %.2e tolerance units, limit %.2e)\n",
                   emax, max_units);
      return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cvode_batch: %s\n", e.what());
    return 1;
  }
  return 0;
}
