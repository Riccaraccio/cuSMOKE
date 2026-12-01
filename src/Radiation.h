#pragma once
// Optically thin radiation in the batch-reactor RHS (M3.1): which species
// absorb, and the temperature of the surroundings. Values only, no device
// memory: kernels take a Radiation by value, so the indices sit in the
// kernel's parameter bank and all lanes of a warp read the same one. No CUDA
// and no OpenSMOKE++ here, so CUDA-free interfaces (RoswBatch.h,
// CvodeBatch.h, the C API) can carry it. Device side: Radiation.cuh.
//
// The model is OpenSMOKE++'s TransportPropertiesMap_CHEMKIN::kPlanckMix,
// which the sandbox's gas reactor calls (radiation.h,
// opensmoke_optically_thin; reactors.h adds it to the energy equation):
//   kP       = P[bar] * sum_i K_i(T) x_i          [1/m], K_i in 1/(m bar)
//   divq_rad = -4 sigma kP (T^4 - T_env^4)        [W/m^3]
// over the 11 species of RadiationSpecies, in that order. A species missing
// from the mechanism contributes nothing.

#include <cctype>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// Slots of Radiation::index, in OpenSMOKE++'s order.
enum RadiationSpecies : int {
  rad_H2O,
  rad_CO2,
  rad_CO,
  rad_CH4,
  rad_NH3,
  rad_NO,
  rad_N2O,
  rad_C2H2,
  rad_C2H4,
  rad_C3H6,
  rad_NC7H16,
  rad_species_count
};

// The name radiation_from_names looks for in each slot.
inline constexpr const char* radiation_species_names[rad_species_count] = {
    "H2O", "CO2", "CO", "CH4", "NH3", "NO", "N2O", "C2H2", "C2H4", "C3H6", "NC7H16"};

struct Radiation {
  // Species index of each RadiationSpecies slot in the mechanism; -1 if absent.
  int index[rad_species_count] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  double T_env = 300.;   // K, the case's TG0 (300 K is the sandbox's default)
  bool enabled = false;  // default off: the RHS without radiation, as before
};

static_assert(std::is_trivially_copyable_v<Radiation>, "Radiation is passed to kernels by value");

// Radiation for a mechanism, enabled, from its species names in the
// mechanism's order (the order of kinetics.xml). A name matches as written in
// radiation_species_names or in lower case, as OpenSMOKE++ matches it; a
// species the mechanism does not have keeps -1. Throws std::invalid_argument
// if T_env is not a positive, finite temperature.
inline Radiation radiation_from_names(const std::vector<std::string>& names, double T_env) {
  if (!(std::isfinite(T_env) && T_env > 0.))
    throw std::invalid_argument("Radiation: T_env must be a positive temperature in K, got "
                                + std::to_string(T_env));
  Radiation r;
  r.T_env = T_env;
  r.enabled = true;
  for (int s = 0; s < rad_species_count; ++s) {
    const std::string name = radiation_species_names[s];
    std::string lower = name;
    for (char& c : lower)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (std::size_t k = 0; k < names.size(); ++k)
      if (names[k] == name || names[k] == lower)
        r.index[s] = static_cast<int>(k);
  }
  return r;
}

// Throws std::invalid_argument unless r is off, or on with a positive, finite
// T_env and every index in [-1, ns): what a kernel may index the mechanism's
// species with. `who` prefixes the message.
inline void check_radiation(const Radiation& r, int ns, const char* who) {
  if (!r.enabled)
    return;
  if (!(std::isfinite(r.T_env) && r.T_env > 0.))
    throw std::invalid_argument(std::string(who) + ": radiation T_env must be a positive "
                                "temperature in K, got " + std::to_string(r.T_env));
  for (int s = 0; s < rad_species_count; ++s)
    if (r.index[s] < -1 || r.index[s] >= ns)
      throw std::invalid_argument(std::string(who) + ": radiation index of "
                                  + radiation_species_names[s] + " is "
                                  + std::to_string(r.index[s]) + ", the mechanism has "
                                  + std::to_string(ns) + " species");
}
