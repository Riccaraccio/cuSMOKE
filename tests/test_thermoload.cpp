// M1.3: species thermo tables from a real mechanism (folder given as argv[1] by
// CMake) through the adapter, uploaded through Thermo, and checked:
//   1. every table survives the round trip, read through the view's pointers;
//   2. the adapter agrees bit for bit with OpenSMOKE++'s ThermodynamicsMap
//      (NASA_LowT/NASA_HighT/NASA_TRange/MW).
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable; the copy kernel lives in table_check.cu.
#include <cstdio>
#include <vector>
#include "ThermoView.cuh"
#include "table_check.h"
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

  if (!ok) {
    std::fprintf(stderr, "thermoload: FAILED\n");
    return 1;
  }
  return 0;
}
