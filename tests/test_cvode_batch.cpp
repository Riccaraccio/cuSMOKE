// M3.3: option A (cvode_batch, src/CvodeBatch.h) against the M3.2 CPU
// reference. Integrates the initial states of a make_reference dataset with
// one CVODE over the batch on the GPU, and reports the error of every state
// in units of the GPU tolerance (batch_dataset.h), plus CVODE's counters.
//
//   test_cvode_batch <kinetics-folder> <reference> [--rtol R] [--atol-Y A]
//                    [--atol-T A] [--max E] [--out FILE] [--solver lu|spgmr]
//                    [--nonnegative 1] [--dgmax G] [--msbp K] [--lanes 0|8|16|32]
//                    [--fused 0|1]
//
// --solver: lu (default) the direct sparse LU of M3.5 (CvodeDirectLu), on
// the Jacobian pattern with third bodies exact and its minimum-degree LU;
// spgmr the matrix-free SPGMR of M3.3. --nonnegative 1: with CVODE's
// Y_k >= 0 constraint (off by default, CvodeTolerances). --dgmax and --msbp:
// redo the linear-solver setup when gamma changes by more than G, or every K
// steps (CvodeTolerances::dgmax_lsetup, lsetup_frequency; default CVODE's).
// --lanes: the kernels of the direct LU (CvodeDirectLu::lanes): 8, 16 or 32
// lanes per state with WarpBatch (default 32), 0 the thread-per-state ones.
// --fused: CvodeDirectLu::fused_setup, 1 (default) the LU setup assembles
// I - gamma J in its kernel, 0 CVODE forms it with SUNMatScaleAddI.
//
// Default tolerances: CvodeTolerances. Fails if some state's error exceeds
// --max tolerance units (default 10; CMake passes a limit per batch, since
// near ignition the global error of any integrator is far above its local
// tolerance: docs/reference.md). --out writes the GPU end states as a
// dataset, for compare_batch.
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable (CLAUDE.md).
#include "CvodeBatch.h"
#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "batch_dataset.h"
#include "opensmoke/MechanismFromOpenSMOKE.h"  // the only OpenSMOKE++ include in this executable
#include "opensmoke/ThermoFromOpenSMOKE.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3 || argc % 2 == 0) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> <reference> [--rtol R] [--atol-Y A] "
                 "[--atol-T A] [--max E] [--out FILE] [--solver lu|spgmr] [--nonnegative 1]\n"
                 "       [--dgmax G] [--msbp K] [--lanes 0|8|16|32] [--fused 0|1]\n",
                 argv[0]);
    return 2;
  }
  CvodeTolerances tol;
  double max_units = 10.;
  std::string out, solver = "lu";
  int lanes = CvodeDirectLu{}.lanes;
  bool fused = CvodeDirectLu{}.fused_setup;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--rtol")
      tol.rtol = std::atof(v.c_str());
    else if (a == "--atol-Y")
      tol.atol_Y = std::atof(v.c_str());
    else if (a == "--atol-T")
      tol.atol_T = std::atof(v.c_str());
    else if (a == "--max")
      max_units = std::atof(v.c_str());
    else if (a == "--out")
      out = v;
    else if (a == "--solver" && (v == "spgmr" || v == "lu"))
      solver = v;
    else if (a == "--nonnegative")
      tol.nonnegative = (v == "1");
    else if (a == "--dgmax")
      tol.dgmax_lsetup = std::atof(v.c_str());
    else if (a == "--msbp")
      tol.lsetup_frequency = std::atoi(v.c_str());
    else if (a == "--lanes")
      lanes = std::atoi(v.c_str());
    else if (a == "--fused")
      fused = (v == "1");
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
    const MechanismTables mt = tables_from_opensmoke(kineticsMap, ptree);
    Mechanism mech(mt);
    Thermo thermo(thermo_tables_from_opensmoke(ptree));

    const BatchDataset ref = read_dataset(argv[2]);
    require_properties(ref, false, argv[2]);  // option A freezes rho and cp
    require_no_radiation(ref, argv[2]);       // and has no radiation in cvode_batch
    if (ref.ns != static_cast<int>(thermodynamicsMap.NumberOfSpecies())
        || ref.species != thermodynamicsMap.NamesOfSpecies())
      throw std::runtime_error(std::string(argv[2]) + ": species differ from the mechanism's");
    std::printf("cvode_batch: %s, batch %s, %d states, ns = %d, dt = %g s\n", ref.mechanism.c_str(),
                ref.batch.c_str(), ref.n, ref.ns, ref.dt);

    // The direct LU's pattern and schedule, once per mechanism (--solver lu).
    SparsePattern pattern;
    std::unique_ptr<LuSchedule> sched;
    LuScheduleView lu_view{};
    CvodeDirectLu direct;
    if (solver == "lu") {
      pattern = jacobian_pattern(mt, ThirdBody::Exact);
      sched = std::make_unique<LuSchedule>(symbolic_lu(pattern, minimum_degree_order(pattern)));
      lu_view = sched->view();
      direct.pattern = &pattern;
      direct.lu = &lu_view;
      direct.lanes = lanes;
      direct.fused_setup = fused;
      std::printf("cvode_batch: direct sparse LU, nnz(J) %d, nnz(L+U) %d, %s, %s\n",
                  pattern.nnz(), lu_view.nnz_lu,
                  lanes == 0 ? "thread-per-state"
                             : (std::to_string(lanes) + " lanes per state").c_str(),
                  fused ? "I - gamma J in the LU setup" : "I - gamma J by CVODE");
    }

    std::vector<double> y = ref.y0;
    const auto t0 = std::chrono::steady_clock::now();
    const CvodeStats st =
        cvode_batch(mech.view(), thermo.view(), ref.n, ref.dt, y.data(), ref.P.data(),
                    ref.rho.data(), ref.cp.data(), tol, solver == "lu" ? &direct : nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf(
        "cvode_batch: %.3f s wall (setup, transfers and integration)\n"
        "  steps %ld, RHS evals %ld (+ %ld for Jacobian-vector products = %ld "
        "batch_rhs launches)\n"
        "  Newton iters %ld, linear iters %ld, error test fails %ld, Newton fails %ld, "
        "linear fails %ld\n"
        "  Jacobian evals %ld, linear solver setups %ld, constraint fails %ld, "
        "constraint corrections %ld\n",
        std::chrono::duration<double>(t1 - t0).count(), st.steps, st.rhs_evals, st.lin_rhs_evals,
        st.rhs_evals + st.lin_rhs_evals, st.newton_iters, st.linear_iters, st.error_test_fails,
        st.newton_fails, st.linear_fails, st.jac_evals, st.lin_setups, st.constraint_fails,
        st.constraint_corrections);

    const Tolerances t{tol.rtol, tol.atol_Y, tol.atol_T};
    const double emax = print_comparison(ref, y, t);

    if (!out.empty()) {
      BatchDataset res = ref;
      res.y1 = y;
      res.tol = t;
      res.integrator = std::string("cuSMOKE cvode_batch (option A, GPU, ")
                       + (solver == "lu" ? (lanes == 0 ? "sparse LU, thread-per-state"
                                                       : "sparse LU, warp-per-state")
                                         : "SPGMR")
                       + (tol.nonnegative ? ", Y >= 0 constraint)" : ")");
      res.steps.assign(res.n, st.steps);  // one step sequence for the whole batch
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
