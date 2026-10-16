#pragma once
// OpenSMOKE++ kinetics.xml -> ThermoTables (optional adapter, target
// cusmoke_opensmoke). Reads the NASA-7 block exactly as
// ThermodynamicsMap_CHEMKIN::ImportCoefficientsFromXMLFile does, so values are
// bit-identical. Needs only Boost.PropertyTree, not the OpenSMOKE++ headers.
//
// Per species, opensmoke.Thermodynamics.NASA-coefficients holds 18 numbers:
//   [0..6] high-T a1..a7, [7..13] low-T a1..a7, [14] T_low, [15] T_high,
//   [16] T_mid, [17] MW (kg/kmol), species in mechanism order.

#include "ThermoTables.h"

#include <boost/property_tree/ptree.hpp>

#include <sstream>
#include <stdexcept>
#include <string>

inline ThermoTables thermo_tables_from_opensmoke(const boost::property_tree::ptree& ptree) {
  const std::string type = ptree.get<std::string>("opensmoke.Thermodynamics.<xmlattr>.type", "");
  if (type != "NASA")
    throw std::runtime_error("thermo_tables_from_opensmoke: thermodynamics type '" + type
                             + "' not supported (need NASA)");

  ThermoTables t;
  t.ns = ptree.get<int>("opensmoke.NumberOfSpecies");
  std::istringstream in(ptree.get<std::string>("opensmoke.Thermodynamics.NASA-coefficients"));
  for (int k = 0; k < t.ns; ++k) {
    double c[18];
    for (double& x : c)
      in >> x;
    if (!in)
      throw std::runtime_error("thermo_tables_from_opensmoke: NASA coefficients of species "
                               + std::to_string(k) + " missing or malformed");
    t.nasa_high.insert(t.nasa_high.end(), c, c + 7);
    t.nasa_low.insert(t.nasa_low.end(), c + 7, c + 14);
    t.T_low.push_back(c[14]);
    t.T_high.push_back(c[15]);
    t.T_mid.push_back(c[16]);
    t.MW.push_back(c[17]);
  }
  return t;
}
