// M1.2: Mechanism on a hand-written mechanism, without OpenSMOKE++.
//   1. A valid 4-reaction mechanism with one reaction in each family uploads,
//      and every table survives the round trip through a kernel.
//   2. Each validation rule fires on a table that breaks it, with a message
//      naming the problem, before anything is allocated.
#include <cstdio>
#include <stdexcept>
#include <string>
#include "MechanismView.cuh"
#include "table_check.h"

// 3 species, 4 reactions: r0 elementary, r1 third body, r2 Troe falloff, r3 PLOG.
static MechanismTables fake() {
  MechanismTables t;
  t.ns = 3;
  t.nr = 4;
  t.lnA    = {1.5, 2.5, -0.0, 3.5};   // -0.0: the copy must keep the sign bit
  t.beta   = {-1.4, 0.5, 0., 2.};
  t.EoverR = {100., 200., 300., 400.};

  t.reac_ptr = {0, 1, 3, 4, 5};
  t.reac_idx = {0, 1, 2, 0, 1};
  t.reac_nu  = {2., 1., 1., 1., 1.};
  t.prod_ptr = {0, 2, 3, 4, 6};
  t.prod_idx = {0, 2, 1, 2, 0, 2};
  t.prod_nu  = {1., 2., 0.25, 1., 0.999958333333333, 4.1666667e-05};
  t.reversible = {1, 1, 0, 1};

  t.tb_rxn = {1};
  t.tb_ptr = {0, 2};
  t.tb_idx = {0, 2};
  t.tb_eff = {1.5, -0.17};

  t.fo_rxn    = {2};
  t.fo_type   = {kFalloffTroe};
  t.fo_lnA    = {20.};
  t.fo_beta   = {0.44};
  t.fo_EoverR = {0.};
  t.fo_par    = {0.67, 1e-30, 1e30, 0., 0.};
  t.fo_ptr    = {0, 1};
  t.fo_idx    = {1};
  t.fo_eff    = {9.};

  t.plog_rxn     = {3};
  t.plog_ptr     = {0, 2};              // two pressure levels
  t.plog_lnP     = {4.6, 11.5};
  t.plog_lev_ptr = {0, 1, 3};           // the second level has two summed sets
  t.plog_lnA     = {10., 11., 12.};
  t.plog_beta    = {0., 1., -1.};
  t.plog_EoverR  = {1000., 2000., 3000.};
  return t;
}

static int failures = 0;

static void expect_valid() {
  const MechanismTables t = fake();
  Mechanism m(t);
  const MechanismView v = m.view();
  bool ok = true;
  ok &= round_trip("lnA",          v.lnA,          t.lnA);
  ok &= round_trip("beta",         v.beta,         t.beta);
  ok &= round_trip("EoverR",       v.EoverR,       t.EoverR);
  ok &= round_trip("reac_ptr",     v.reac_ptr,     t.reac_ptr);
  ok &= round_trip("reac_idx",     v.reac_idx,     t.reac_idx);
  ok &= round_trip("reac_nu",      v.reac_nu,      t.reac_nu);
  ok &= round_trip("prod_ptr",     v.prod_ptr,     t.prod_ptr);
  ok &= round_trip("prod_idx",     v.prod_idx,     t.prod_idx);
  ok &= round_trip("prod_nu",      v.prod_nu,      t.prod_nu);
  ok &= round_trip("reversible",   v.reversible,   t.reversible);
  ok &= round_trip("tb_rxn",       v.tb_rxn,       t.tb_rxn);
  ok &= round_trip("tb_ptr",       v.tb_ptr,       t.tb_ptr);
  ok &= round_trip("tb_idx",       v.tb_idx,       t.tb_idx);
  ok &= round_trip("tb_eff",       v.tb_eff,       t.tb_eff);
  ok &= round_trip("fo_rxn",       v.fo_rxn,       t.fo_rxn);
  ok &= round_trip("fo_type",      v.fo_type,      t.fo_type);
  ok &= round_trip("fo_lnA",       v.fo_lnA,       t.fo_lnA);
  ok &= round_trip("fo_beta",      v.fo_beta,      t.fo_beta);
  ok &= round_trip("fo_EoverR",    v.fo_EoverR,    t.fo_EoverR);
  ok &= round_trip("fo_par",       v.fo_par,       t.fo_par);
  ok &= round_trip("fo_ptr",       v.fo_ptr,       t.fo_ptr);
  ok &= round_trip("fo_idx",       v.fo_idx,       t.fo_idx);
  ok &= round_trip("fo_eff",       v.fo_eff,       t.fo_eff);
  ok &= round_trip("plog_rxn",     v.plog_rxn,     t.plog_rxn);
  ok &= round_trip("plog_ptr",     v.plog_ptr,     t.plog_ptr);
  ok &= round_trip("plog_lnP",     v.plog_lnP,     t.plog_lnP);
  ok &= round_trip("plog_lev_ptr", v.plog_lev_ptr, t.plog_lev_ptr);
  ok &= round_trip("plog_lnA",     v.plog_lnA,     t.plog_lnA);
  ok &= round_trip("plog_beta",    v.plog_beta,    t.plog_beta);
  ok &= round_trip("plog_EoverR",  v.plog_EoverR,  t.plog_EoverR);
  ok &= same_count("reac_nnz",  v.reac_nnz,  5);
  ok &= same_count("prod_nnz",  v.prod_nnz,  6);
  ok &= same_count("ntb",       v.ntb,       1);
  ok &= same_count("tb_nnz",    v.tb_nnz,    2);
  ok &= same_count("nfo",       v.nfo,       1);
  ok &= same_count("fo_nnz",    v.fo_nnz,    1);
  ok &= same_count("nplog",     v.nplog,     1);
  ok &= same_count("plog_nlev", v.plog_nlev, 2);
  ok &= same_count("plog_nset", v.plog_nset, 3);
  if (!ok)
    ++failures;
}

// Breaks one rule of the fake mechanism and expects std::invalid_argument
// whose message contains `expect`.
template <typename Edit>
static void expect_reject(const char* what, const std::string& expect, Edit edit) {
  MechanismTables t = fake();
  edit(t);
  try {
    Mechanism m(t);
    std::fprintf(stderr, "FAIL %s: accepted\n", what);
    ++failures;
  } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find(expect) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: message \"%s\" does not mention \"%s\"\n", what, e.what(),
                   expect.c_str());
      ++failures;
    }
  }
}

int main() {
  expect_valid();

  using T = MechanismTables;
  expect_reject("ns = 0", "species", [](T& t) { t.ns = 0; });
  expect_reject("nr = 0", "reactions", [](T& t) { t.nr = 0; });
  expect_reject("short beta", "beta", [](T& t) { t.beta.pop_back(); });
  expect_reject("short reac_ptr", "reac_ptr", [](T& t) { t.reac_ptr.pop_back(); });
  expect_reject("prod_ptr[0] != 0", "prod_ptr[0]", [](T& t) { t.prod_ptr[0] = 1; });
  expect_reject("decreasing prod_ptr", "non-decreasing", [](T& t) { t.prod_ptr = {0, 3, 2, 4, 6}; });
  expect_reject("short prod_nu", "prod values", [](T& t) { t.prod_nu.pop_back(); });
  expect_reject("reac_idx == ns", "reac_idx", [](T& t) { t.reac_idx[1] = 3; });
  expect_reject("prod_idx < 0", "prod_idx", [](T& t) { t.prod_idx[0] = -1; });
  expect_reject("reversible = 2", "reversible", [](T& t) { t.reversible[0] = 2; });
  expect_reject("tb_rxn out of range", "tb_rxn", [](T& t) { t.tb_rxn[0] = 4; });
  expect_reject("tb_eff short", "tb values", [](T& t) { t.tb_eff.pop_back(); });
  expect_reject("tb and falloff overlap", "in both", [](T& t) {
    t.tb_rxn = {1, 2};
    t.tb_ptr = {0, 2, 2};
  });
  expect_reject("falloff and PLOG overlap", "in both", [](T& t) { t.plog_rxn[0] = 2; });
  expect_reject("unsorted family", "strictly increasing", [](T& t) {
    t.tb_rxn = {1, 0};
    t.tb_ptr = {0, 2, 2};
  });
  expect_reject("fo_par short", "fo_par", [](T& t) { t.fo_par.pop_back(); });
  expect_reject("unknown fo_type", "fo_type", [](T& t) { t.fo_type[0] = 7; });
  expect_reject("Troe T*** = 0", "Troe", [](T& t) { t.fo_par[1] = 0.; });
  expect_reject("SRI c = 0", "SRI", [](T& t) {
    t.fo_type[0] = kFalloffSRI;
    t.fo_par = {1., 2., 0., 1., 0.};
  });
  expect_reject("PLOG level without sets", "plog_lev_ptr", [](T& t) { t.plog_lev_ptr = {0, 1, 1}; });
  expect_reject("PLOG reaction without levels", "plog_ptr", [](T& t) {
    t.plog_ptr = {0, 0};
  });
  expect_reject("PLOG pressures not increasing", "plog_lnP", [](T& t) { t.plog_lnP = {11.5, 4.6}; });
  expect_reject("plog_lnA short", "plog_lnA", [](T& t) { t.plog_lnA.pop_back(); });

  if (failures != 0) {
    std::fprintf(stderr, "mechanism: %d check(s) FAILED\n", failures);
    return 1;
  }
  return 0;
}
