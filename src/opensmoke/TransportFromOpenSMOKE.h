#pragma once
// OpenSMOKE++ kinetics.xml -> TransportTables (GPU transport, Phase 2). Reads
// the opensmoke.Transport block in the order of
// TransportPropertiesMap_CHEMKIN::ImportCoefficientsFromASCIIFile (format
// "07-12-2023", the one the OpenSMOKE++ v0.23 preprocessor writes), so the
// coefficients are bit-identical to the CPU map's. Needs only
// Boost.PropertyTree, not the OpenSMOKE++ headers.
//
// The block: the number of light species, then per species j in mechanism
// order: MW; 4 conductivity fits; 4 viscosity fits; 4 self-diffusion fits;
// 4 binary-diffusion fits for each k = j+1 .. ns-1; and, if MW <= 5 kg/kmol,
// 4 thermal-diffusion-ratio fits for each k = 0 .. ns-1. Then "E".

#include "TransportTables.h"

#include <boost/property_tree/ptree.hpp>

#include <sstream>
#include <stdexcept>
#include <string>

inline TransportTables transport_tables_from_opensmoke(const boost::property_tree::ptree& ptree) {
  const std::string type = ptree.get<std::string>("opensmoke.Transport.<xmlattr>.type", "");
  if (type != "CHEMKIN")
    throw std::runtime_error("transport type '" + type + "' not supported (need CHEMKIN)");
  const std::string version = ptree.get<std::string>("opensmoke.Transport.<xmlattr>.version", "");
  if (version != "07-12-2023")
    throw std::runtime_error("transport block version '" + version
                             + "' not supported (need 07-12-2023)");

  // OpenSMOKE++'s PhysicalConstants::MAX_MW_THERMALDIFFUSION_RATIOS
  const double max_mw_light = 5.;

  TransportTables t;
  t.ns = ptree.get<int>("opensmoke.NumberOfSpecies");
  const std::size_t ns = static_cast<std::size_t>(t.ns);
  std::istringstream in(ptree.get<std::string>("opensmoke.Transport"));
  int count_light = 0;
  in >> count_light;

  t.MW.resize(ns);
  t.lambda_fit.assign(4 * ns, 0.);
  t.diff_fit.assign(4 * ns * ns, 0.);
  std::vector<double> teta;  // [l][k][m], as read
  for (std::size_t j = 0; j < ns; ++j) {
    double c[12];
    in >> t.MW[j];
    for (double& x : c)
      in >> x;  // conductivity, viscosity, self-diffusion
    for (int m = 0; m < 4; ++m)
      t.lambda_fit[m * ns + j] = c[m];
    for (std::size_t k = j + 1; k < ns; ++k)
      for (std::size_t m = 0; m < 4; ++m) {
        double v;
        in >> v;
        t.diff_fit[m * ns * ns + j * ns + k] = v;
        t.diff_fit[m * ns * ns + k * ns + j] = v;
      }
    if (t.MW[j] <= max_mw_light) {
      t.light.push_back(static_cast<int>(j));
      for (std::size_t k = 0; k < 4 * ns; ++k) {
        double v;
        in >> v;
        teta.push_back(v);
      }
    }
    if (!in)
      throw std::runtime_error("transport coefficients of species " + std::to_string(j)
                               + " missing or malformed");
  }
  std::string tag;
  in >> tag;
  if (tag != "E")
    throw std::runtime_error("transport block does not end with E");
  if (count_light != t.nl())
    throw std::runtime_error("transport block announces " + std::to_string(count_light)
                             + " light species, found " + std::to_string(t.nl()));

  const std::size_t nl = t.light.size();
  t.teta_fit.assign(4 * nl * ns, 0.);
  for (std::size_t l = 0; l < nl; ++l)
    for (std::size_t k = 0; k < ns; ++k)
      for (std::size_t m = 0; m < 4; ++m)
        t.teta_fit[m * nl * ns + l * ns + k] = teta[(l * ns + k) * 4 + m];
  return t;
}
