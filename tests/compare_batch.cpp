// M3.2: compares the end states of two batch datasets (batch_dataset.h), e.g.
// a GPU integrator's output against the CPU reference of make_reference. The
// error of each state is in units of the tolerance:
//   e_s = max_k |y_k - yref_k| / (rtol |yref_k| + atol_k)
// with the tolerances of <result> unless given. Prints the distribution per
// state kind, the worst states, and the step counts of both.
//
//   compare_batch <reference> <result> [--rtol R] [--atol-Y A] [--atol-T A] [--max E]
//                 [--states M] [--csv FILE]
//
// --states M compares the first M states of both files (e.g. a large run
// against a reference of its first M states). --csv writes one line per
// state: state, kind, err (e_s), component (the species or T that sets e_s),
// T_ref, dT (result - reference, K).
//
// Exits 1 if the initial states differ, or if --max is given and some e_s
// exceeds it. No OpenSMOKE++, SUNDIALS or GPU needed.
#include "batch_dataset.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3 || argc % 2 == 0) {
    std::fprintf(stderr,
                 "usage: %s <reference> <result> [--rtol R] [--atol-Y A] [--atol-T A] "
                 "[--max E] [--states M] [--csv FILE]\n",
                 argv[0]);
    return 2;
  }
  try {
    BatchDataset ref = read_dataset(argv[1]);
    BatchDataset res = read_dataset(argv[2]);
    Tolerances tol = res.tol;
    double max_units = -1.;
    int states = -1;
    std::string csv;
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string a = argv[i];
      const double v = std::atof(argv[i + 1]);
      if (a == "--csv") {
        csv = argv[i + 1];
        continue;
      }
      if (a == "--states") {
        states = std::atoi(argv[i + 1]);
        if (states < 1 || states > ref.n || states > res.n) {
          std::fprintf(stderr, "compare_batch: --states %d outside [1, %d]\n", states,
                       std::min(ref.n, res.n));
          return 2;
        }
        continue;
      }
      if (a == "--rtol")
        tol.rtol = v;
      else if (a == "--atol-Y")
        tol.atol_Y = v;
      else if (a == "--atol-T")
        tol.atol_T = v;
      else if (a == "--max")
        max_units = v;
      else {
        std::fprintf(stderr, "unknown option %s\n", a.c_str());
        return 2;
      }
    }

    if (states > 0) {
      ref = first_states(ref, states);
      res = first_states(res, states);
    }

    // Same problem: species, dt, and initial states bit for bit.
    if (ref.ns != res.ns || ref.n != res.n || ref.species != res.species || ref.dt != res.dt
        || ref.y0 != res.y0 || ref.P != res.P || ref.rho != res.rho || ref.cp != res.cp) {
      std::fprintf(stderr,
                   "compare_batch: the two files are not the same problem (species, dt, "
                   "initial states, P, rho or cp differ)\n");
      return 1;
    }
    std::printf("compare_batch: %s, batch %s, %d states, ns = %d, dt = %g s\n",
                ref.mechanism.c_str(), ref.batch.c_str(), ref.n, ref.ns, ref.dt);
    std::printf("  reference: %s (rtol %.1e, atol_Y %.1e, atol_T %.1e, %s rho and cp)\n",
                ref.integrator.c_str(), ref.tol.rtol, ref.tol.atol_Y, ref.tol.atol_T,
                properties_name(ref.variable_properties));
    std::printf("  result:    %s (rtol %.1e, atol_Y %.1e, atol_T %.1e, %s rho and cp)\n",
                res.integrator.c_str(), res.tol.rtol, res.tol.atol_Y, res.tol.atol_T,
                properties_name(res.variable_properties));
    if (ref.variable_properties != res.variable_properties)
      std::printf("  note: the two files integrate different physics (frozen against variable "
                  "rho and cp)\n");
    if (ref.radiation_T_env != res.radiation_T_env)
      std::printf("  note: the two files integrate different physics (reference: %s, result: "
                  "%s)\n",
                  radiation_name(ref.radiation_T_env).c_str(),
                  radiation_name(res.radiation_T_env).c_str());

    auto steps = [](const BatchDataset& d) {
      std::vector<std::int64_t> s = d.steps;
      std::sort(s.begin(), s.end());
      return s.empty() ? std::pair<long, long>{0, 0}
                       : std::pair<long, long>{static_cast<long>(s[s.size() / 2]),
                                               static_cast<long>(s.back())};
    };
    const auto [ref_med, ref_max] = steps(ref);
    const auto [res_med, res_max] = steps(res);
    std::printf("  steps per state, median / max: reference %ld / %ld, result %ld / %ld\n", ref_med,
                ref_max, res_med, res_max);

    const double emax = print_comparison(ref, res.y1, tol);
    if (!csv.empty()) {
      std::FILE* f = std::fopen(csv.c_str(), "w");
      if (!f)
        throw std::runtime_error("cannot write " + csv);
      const std::vector<StateError> e = tolerance_units(ref, res.y1, tol);
      const std::size_t nv = ref.nv();
      std::fprintf(f, "state,kind,err,component,T_ref,dT\n");
      for (int s = 0; s < ref.n; ++s) {
        const double Tr = ref.y1[s * nv + ref.ns];
        std::fprintf(f, "%d,%s,%.6e,%s,%.10g,%.6e\n", s, kind_name(ref.kind[s]), e[s].units,
                     e[s].component == ref.ns ? "T" : ref.species[e[s].component].c_str(), Tr,
                     res.y1[s * nv + ref.ns] - Tr);
      }
      std::fclose(f);
    }
    if (max_units >= 0. && !(emax <= max_units)) {
      std::fprintf(stderr, "compare_batch: FAILED (max %.2e above %.2e)\n", emax, max_units);
      return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "compare_batch: %s\n", e.what());
    return 1;
  }
  return 0;
}
