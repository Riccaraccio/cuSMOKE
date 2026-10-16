// M1.3: Thermo on hand-written tables, without OpenSMOKE++.
//   1. Valid tables upload, and every table survives the round trip through a kernel.
//   2. Each validation rule fires on a table that breaks it, with a message
//      naming the problem, before anything is allocated.
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include "ThermoView.cuh"
#include "table_check.h"

// 2 species with distinct, recognisable coefficients.
static ThermoTables fake() {
  ThermoTables t;
  t.ns = 2;
  for (int k = 0; k < t.ns; ++k)
    for (int i = 0; i < 7; ++i) {
      t.nasa_low.push_back(k + 0.1 * i);
      t.nasa_high.push_back(-k - 0.01 * i);
    }
  t.nasa_low[0] = -0.0;  // the copy must keep the sign bit
  t.T_low  = {200., 300.};
  t.T_mid  = {1000., 1200.};
  t.T_high = {3500., 5000.};
  t.MW     = {2.016, 31.998};
  return t;
}

static int failures = 0;

static void expect_valid() {
  const ThermoTables t = fake();
  Thermo th(t);
  const ThermoView v = th.view();
  bool ok = true;
  ok &= round_trip("nasa_low",  v.nasa_low,  t.nasa_low);
  ok &= round_trip("nasa_high", v.nasa_high, t.nasa_high);
  ok &= round_trip("T_low",     v.T_low,     t.T_low);
  ok &= round_trip("T_mid",     v.T_mid,     t.T_mid);
  ok &= round_trip("T_high",    v.T_high,    t.T_high);
  ok &= round_trip("MW",        v.MW,        t.MW);
  ok &= same_count("ns", v.ns, 2);
  if (!ok)
    ++failures;
}

// Breaks one rule and expects std::invalid_argument whose message contains `expect`.
template <typename Edit>
static void expect_reject(const char* what, const std::string& expect, Edit edit) {
  ThermoTables t = fake();
  edit(t);
  try {
    Thermo th(t);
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

  using T = ThermoTables;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  expect_reject("ns = 0", "species", [](T& t) { t.ns = 0; });
  expect_reject("short nasa_low", "nasa_low", [](T& t) { t.nasa_low.pop_back(); });
  expect_reject("long nasa_high", "nasa_high", [](T& t) { t.nasa_high.push_back(1.); });
  expect_reject("short T_mid", "T_mid", [](T& t) { t.T_mid.pop_back(); });
  expect_reject("short MW", "MW", [](T& t) { t.MW.pop_back(); });
  expect_reject("NaN coefficient", "nasa_low[3] is not finite", [&](T& t) { t.nasa_low[3] = nan; });
  expect_reject("infinite T_high", "T_high[0] is not finite", [&](T& t) { t.T_high[0] = inf; });
  expect_reject("T_mid <= T_low", "T_low < T_mid < T_high", [](T& t) { t.T_mid[0] = 200.; });
  expect_reject("T_mid >= T_high", "T_low < T_mid < T_high", [](T& t) { t.T_mid[1] = 6000.; });
  expect_reject("MW = 0", "MW must be > 0", [](T& t) { t.MW[0] = 0.; });

  if (failures != 0) {
    std::fprintf(stderr, "thermo: %d check(s) FAILED\n", failures);
    return 1;
  }
  return 0;
}
