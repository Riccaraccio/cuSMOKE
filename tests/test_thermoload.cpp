// M1.3: species thermo tables from a real mechanism (folder given as argv[1] by
// CMake) through the adapter, uploaded through Thermo, and checked:
//   1. every table survives the round trip, read through the view's pointers;
//   2. the adapter agrees bit for bit with OpenSMOKE++'s ThermodynamicsMap
//      (NASA_LowT/NASA_HighT/NASA_TRange/MW);
//   3. cp/R, h/RT, s/R, g/RT evaluated on the GPU (ThermoDevice.cuh) agree with
//      the ThermodynamicsMap over 300-3000 K and at/beside every T_mid.
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable; the kernels live in table_check.cu and thermo_eval.cu.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "ThermoView.cuh"
#include "table_check.h"
#include "thermo_eval.h"
#include "opensmoke/ThermoFromOpenSMOKE.h"
#include "OpenSMOKEpp"  // the only OpenSMOKE++ include in this executable
#include "maps/Maps_CHEMKIN"

// The adapter's tables against the ThermodynamicsMap built from the same file.
static bool cross_check(const OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, const ThermoTables& t) {
  bool ok = same_count("ns", t.ns, thermo.NumberOfSpecies());
  if (!ok)
    return false;
  std::vector<double> low, high, T_low, T_mid, T_high, MW;
  for (int k = 0; k < t.ns; ++k) {
    double c[7], r[3];
    thermo.NASA_LowT(k, c);
    low.insert(low.end(), c, c + 7);
    thermo.NASA_HighT(k, c);
    high.insert(high.end(), c, c + 7);
    thermo.NASA_TRange(k, r);  // T_low, T_high, T_mid
    T_low.push_back(r[0]);
    T_high.push_back(r[1]);
    T_mid.push_back(r[2]);
    MW.push_back(thermo.MW(k));
  }
  ok &= same("nasa_low vs OpenSMOKE++", t.nasa_low, low);
  ok &= same("nasa_high vs OpenSMOKE++", t.nasa_high, high);
  ok &= same("T_low vs OpenSMOKE++", t.T_low, T_low);
  ok &= same("T_mid vs OpenSMOKE++", t.T_mid, T_mid);
  ok &= same("T_high vs OpenSMOKE++", t.T_high, T_high);
  ok &= same("MW vs OpenSMOKE++", t.MW, MW);
  return ok;
}

// 300-3000 K every 10 K, plus each species' T_mid and the doubles just below
// and above it: at T_mid itself the low set applies (strict T > T_mid), and
// the two fits do not join exactly, so taking the wrong side shows up.
static std::vector<double> sweep_temperatures(const ThermoTables& t) {
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> T;
  for (int i = 0; i <= 270; ++i)
    T.push_back(300. + 10. * i);
  for (double Tm : t.T_mid) {
    T.push_back(Tm);
    T.push_back(std::nextafter(Tm, -inf));
    T.push_back(std::nextafter(Tm, inf));
  }
  std::sort(T.begin(), T.end());
  T.erase(std::unique(T.begin(), T.end()), T.end());
  return T;
}

// Device thermo against the ThermodynamicsMap at every sweep temperature.
// Error relative to max(|value|, 1): h/RT and g/RT cross zero (h = 0 at 298 K
// for the elements), where a purely relative error is meaningless. Horner vs
// OpenSMOKE++'s explicit powers differ by a few ulp; the target is 1e-10.
static bool device_check(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, const ThermoView& v,
                         const ThermoTables& tt) {
  const double tol = 1e-10;
  const std::vector<double> T = sweep_temperatures(tt);
  const ThermoResults r = eval_thermo(v, T);
  const std::size_t nT = T.size();
  const char* names[4] = {"cp/R", "h/RT", "s/R", "g/RT"};
  const std::vector<double>* got[4] = {&r.cp, &r.h, &r.s, &r.g};
  double worst[4] = {0., 0., 0., 0.};
  int bad = 0;

  std::vector<double> cp(v.ns);
  for (std::size_t i = 0; i < nT; ++i) {
    thermo.SetTemperature(T[i]);
    thermo.cpMolar_Species(cp.data());  // J/kmol/K; cp/R is not public
    const std::vector<double>& h = thermo.Species_H_over_RT();
    const std::vector<double>& s = thermo.Species_S_over_R();
    for (int k = 0; k < v.ns; ++k) {
      const double want[4] = {cp[k] / PhysicalConstants::R_J_kmol, h[k], s[k],
                              h[k] - s[k]};
      for (int p = 0; p < 4; ++p) {
        const double g = (*got[p])[k * nT + i];
        const double err = std::abs(g - want[p]) / std::max(std::abs(want[p]), 1.);
        worst[p] = std::max(worst[p], err);
        if (!(err <= tol) && bad++ < 10)  // !(<=) also catches NaN
          std::fprintf(stderr, "FAIL %s of %s at T = %.17g: %.17g, OpenSMOKE++ %.17g\n",
                       names[p], thermo.NamesOfSpecies()[k].c_str(), T[i], g, want[p]);
      }
    }
  }
  std::printf("thermoload: device thermo at %zu temperatures, max error cp %.1e h %.1e "
              "s %.1e g %.1e\n", nT, worst[0], worst[1], worst[2], worst[3]);
  if (bad > 10)
    std::fprintf(stderr, "FAIL ... %d mismatches in total\n", bad);
  return bad == 0;
}

int main(int argc, char** argv) {
  // Folder with the OpenSMOKE++ preprocessor output (kinetics.xml); CMake passes it.
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <kinetics-folder>\n", argv[0]);
    return 2;
  }
  boost::filesystem::path path_kinetics_input = argv[1];
  OpenSMOKE::CheckKineticsFolder(path_kinetics_input);

  boost::property_tree::ptree ptree;
  boost::property_tree::read_xml((path_kinetics_input / "kinetics.xml").string(), ptree);
  OpenSMOKE::ThermodynamicsMap_CHEMKIN thermodynamicsMap(ptree, false);

  const ThermoTables tt = thermo_tables_from_opensmoke(ptree);
  Thermo thermo(tt);
  const ThermoView v = thermo.view();
  std::printf("thermoload: ns = %d, device tables %zu bytes\n", v.ns, thermo.bytes());

  bool ok = true;

  // 1. Every table, through the pointers kernels will use.
  ok &= round_trip("nasa_low",  v.nasa_low,  tt.nasa_low);
  ok &= round_trip("nasa_high", v.nasa_high, tt.nasa_high);
  ok &= round_trip("T_low",     v.T_low,     tt.T_low);
  ok &= round_trip("T_mid",     v.T_mid,     tt.T_mid);
  ok &= round_trip("T_high",    v.T_high,    tt.T_high);
  ok &= round_trip("MW",        v.MW,        tt.MW);

  // 2. The adapter against OpenSMOKE++ itself.
  ok &= cross_check(thermodynamicsMap, tt);

  // 3. Device evaluation against OpenSMOKE++.
  ok &= device_check(thermodynamicsMap, v, tt);

  if (!ok) {
    std::fprintf(stderr, "thermoload: FAILED\n");
    return 1;
  }
  return 0;
}
