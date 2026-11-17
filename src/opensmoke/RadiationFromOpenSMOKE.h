#pragma once
// OpenSMOKE++ kinetics.xml -> Radiation (optional adapter, target
// cusmoke_opensmoke). Reads the species names as
// TransportPropertiesMap_CHEMKIN::ImportSpeciesFromXMLFile does (the code
// that finds OpenSMOKE++'s own radiating species for kPlanckMix), so the
// indices are the same. Needs only Boost.PropertyTree, not the OpenSMOKE++
// headers.
//
// opensmoke.NamesOfSpecies holds the names separated by white space, in
// mechanism order; opensmoke.NumberOfSpecies their count.

#include "Radiation.h"

#include <boost/property_tree/ptree.hpp>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Species names of the mechanism, in mechanism order.
inline std::vector<std::string> species_names_from_opensmoke(
    const boost::property_tree::ptree& ptree) {
  const int ns = ptree.get<int>("opensmoke.NumberOfSpecies");
  if (ns <= 0)
    throw std::runtime_error("species_names_from_opensmoke: NumberOfSpecies is "
                             + std::to_string(ns));
  std::istringstream in(ptree.get<std::string>("opensmoke.NamesOfSpecies"));
  std::vector<std::string> names(ns);
  for (int k = 0; k < ns; ++k)
    if (!(in >> names[k]))
      throw std::runtime_error("species_names_from_opensmoke: NamesOfSpecies has "
                               + std::to_string(k) + " names, NumberOfSpecies is "
                               + std::to_string(ns));
  return names;
}

// Radiation for the mechanism of kinetics.xml, enabled, with the surroundings
// at T_env [K] (radiation_from_names).
inline Radiation radiation_from_opensmoke(const boost::property_tree::ptree& ptree,
                                          double T_env) {
  return radiation_from_names(species_names_from_opensmoke(ptree), T_env);
}
