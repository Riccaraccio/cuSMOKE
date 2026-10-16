#pragma once
// OpenSMOKE++ -> MechanismTables (optional adapter; the only cuSMOKE code that
// includes OpenSMOKE++). Needs CUSMOKE_WITH_OPENSMOKE (the cusmoke_opensmoke
// CMake target).
//
// Header-only on purpose: OpenSMOKE++ defines non-inline functions in its
// headers, so only ONE translation unit per executable may include it. Include
// this header from that translation unit (a host .cpp; there is no CUDA here).
//
// Sources: stoichiometry and the reversible list from the KineticsMap; kinetic
// parameters from kinetics.xml, parsed exactly as KineticsMap_CHEMKIN and
// PressureLogarithmicRateExpression parse them, so values are bit-identical
// (falloff, PLOG and efficiency data have no public accessors).
//
// Throws std::runtime_error for features the GPU tables do not represent yet,
// instead of producing wrong rates silently.

#include "MechanismTables.h"
#include "OpenSMOKEpp"
#include "maps/Maps_CHEMKIN"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cusmoke_opensmoke_detail {

inline std::runtime_error unsupported(const std::string& what) {
  return std::runtime_error("tables_from_opensmoke: " + what + " not supported yet");
}

// Text of an XML node, or "" if it is absent.
inline std::string text(const boost::property_tree::ptree& pt, const std::string& path) {
  auto child = pt.get_child_optional(path);
  return child ? child->get_value<std::string>() : std::string();
}

// OpenSMOKE "formatted" list: a count, then that many values.
template <typename T>
inline std::vector<T> read_list(std::istream& in) {
  int n = 0;
  in >> n;
  std::vector<T> v(n > 0 ? n : 0);
  for (T& x : v)
    in >> x;
  if (!in)
    throw std::runtime_error("tables_from_opensmoke: malformed list in kinetics.xml");
  return v;
}

template <typename T>
inline std::vector<T> read_list(const boost::property_tree::ptree& pt, const std::string& path) {
  std::istringstream in(text(pt, path));
  if (in.str().empty())
    return {};
  return read_list<T>(in);
}

// 1-based reaction or species list -> 0-based.
inline std::vector<int> zero_based(std::vector<int> v) {
  for (int& x : v)
    --x;
  return v;
}

// Compressed row-major copy of an (nr x ns) sparse matrix: its arrays are CSR.
inline void to_csr(const Eigen::SparseMatrix<double>& m, std::vector<int>& ptr,
                   std::vector<int>& idx, std::vector<double>& val) {
  Eigen::SparseMatrix<double, Eigen::RowMajor> rm = m;
  rm.makeCompressed();
  ptr.assign(rm.outerIndexPtr(), rm.outerIndexPtr() + rm.outerSize() + 1);
  idx.assign(rm.innerIndexPtr(), rm.innerIndexPtr() + rm.nonZeros());
  val.assign(rm.valuePtr(), rm.valuePtr() + rm.nonZeros());
}

// Third-body efficiencies of one reaction: species list, then absolute
// efficiencies; stored as (eff - 1) like KineticsMap_CHEMKIN does.
inline void read_efficiencies(std::istream& in, std::vector<int>& ptr, std::vector<int>& idx,
                              std::vector<double>& eff) {
  const std::vector<int> species = read_list<int>(in);
  const std::vector<double> values = read_list<double>(in);
  if (species.size() != values.size())
    throw std::runtime_error("tables_from_opensmoke: efficiency list length mismatch");
  for (std::size_t j = 0; j < species.size(); ++j) {
    idx.push_back(species[j] - 1);
    eff.push_back(values[j] - 1.);
  }
  ptr.push_back(static_cast<int>(idx.size()));
}

// One PLOG reaction's coefficients (P[atm] A beta E per set, then the A and E
// conversion factors), grouped by pressure as PressureLogarithmicRateExpression::Setup does.
inline void append_plog(const std::vector<double>& c, MechanismTables& t) {
  if (c.size() < 6 || (c.size() - 2) % 4 != 0)
    throw std::runtime_error("tables_from_opensmoke: malformed PLOG coefficients");
  const std::size_t nsets = (c.size() - 2) / 4;
  const double conversion_A = c[c.size() - 2];
  const double conversion_E = c[c.size() - 1];
  const double threshold = 1.e-256;  // as in Setup: log(max(A, threshold))

  std::vector<double> p_atm;
  for (std::size_t i = 0; i < nsets; ++i)
    p_atm.push_back(c[4 * i]);
  std::sort(p_atm.begin(), p_atm.end());
  p_atm.erase(std::unique(p_atm.begin(), p_atm.end()), p_atm.end());

  for (const double p : p_atm) {  // levels in increasing pressure
    t.plog_lnP.push_back(std::log(p * 101325.));
    for (std::size_t i = 0; i < nsets; ++i) {  // sets at this pressure, in file order
      if (c[4 * i] != p)
        continue;
      if (c[4 * i + 1] < 0.)
        throw unsupported("PLOG with a negative A");
      t.plog_lnA.push_back(std::log(std::max(c[4 * i + 1] * conversion_A, threshold)));
      t.plog_beta.push_back(c[4 * i + 2]);
      t.plog_EoverR.push_back(c[4 * i + 3] * conversion_E / PhysicalConstants::R_J_kmol);
    }
    t.plog_lev_ptr.push_back(static_cast<int>(t.plog_lnA.size()));
  }
  t.plog_ptr.push_back(static_cast<int>(t.plog_lnP.size()));
}

}  // namespace cusmoke_opensmoke_detail

// kin must be built from the same ptree (kinetics.xml) that is passed here.
inline MechanismTables tables_from_opensmoke(OpenSMOKE::KineticsMap_CHEMKIN& kin,
                                             const boost::property_tree::ptree& ptree) {
  using namespace cusmoke_opensmoke_detail;
  const std::string K = "opensmoke.Kinetics.";
  const std::string KP = K + "KineticParameters.";

  // Families the tables cannot represent yet: refuse rather than mis-evaluate.
  const char* families[] = {"Reversible-Explicit", "CABR", "Chebyshev", "ExtendedPressureLog",
                            "ExtendedFallOff", "FIT1", "JanevLanger", "LandauTeller"};
  for (const char* f : families)
    if (!read_list<int>(ptree, K + f).empty())
      throw unsupported(std::string(f) + " reactions");
  if (!read_list<int>(ptree, KP + "Direct.negative-lnA").empty())
    throw unsupported("negative A");

  MechanismTables t;
  t.ns = static_cast<int>(kin.thermodynamics().NumberOfSpecies());
  t.nr = static_cast<int>(kin.NumberOfReactions());
  const std::size_t nr = t.nr;

  // Arrhenius, all reactions.
  t.lnA    = read_list<double>(ptree, KP + "Direct.lnA");
  t.beta   = read_list<double>(ptree, KP + "Direct.Beta");
  t.EoverR = read_list<double>(ptree, KP + "Direct.E_over_R");

  // Stoichiometry. Reaction orders must equal the coefficients (elementary
  // reactions): the forward rate uses the reactant orders and the reverse rate
  // the product orders, which OpenSMOKE++ leaves at zero for irreversible reactions.
  OpenSMOKE::StoichiometricMap& st = kin.stoichiometry();
  to_csr(st.stoichiometric_matrix_reactants(), t.reac_ptr, t.reac_idx, t.reac_nu);
  to_csr(st.stoichiometric_matrix_products(), t.prod_ptr, t.prod_idx, t.prod_nu);

  t.reversible.assign(nr, 0);
  for (unsigned int j : kin.IndicesOfReversibleReactions())
    t.reversible[j - 1] = 1;

  {
    const Eigen::SparseMatrix<double> dr =
        st.reactionorders_matrix_reactants() - st.stoichiometric_matrix_reactants();
    if (dr.squaredNorm() != 0.)
      throw unsupported("non-elementary forward reaction orders (FORD)");
    const Eigen::SparseMatrix<double, Eigen::RowMajor> dp =
        st.reactionorders_matrix_products() - st.stoichiometric_matrix_products();
    for (std::size_t r = 0; r < nr; ++r)
      if (t.reversible[r] && dp.row(r).squaredNorm() != 0.)
        throw unsupported("non-elementary reverse reaction orders (RORD)");
  }

  // Third body: <reaction i="j"> species list, efficiency list.
  t.tb_rxn = zero_based(read_list<int>(ptree, K + "ThreeBody"));
  t.tb_ptr = {0};
  if (!t.tb_rxn.empty())
    for (const auto& node : ptree.get_child(KP + "ThreeBody")) {
      if (node.first != "reaction")
        continue;
      std::istringstream in(node.second.get_value<std::string>());
      read_efficiencies(in, t.tb_ptr, t.tb_idx, t.tb_eff);
    }

  // Falloff: k_inf, then per reaction "lindemann | troe n ... | sri n ...",
  // then "thirdbody" + efficiencies (or "species k": not supported).
  t.fo_rxn = zero_based(read_list<int>(ptree, K + "FallOff"));
  t.fo_ptr = {0};
  if (!t.fo_rxn.empty()) {
    t.fo_lnA    = read_list<double>(ptree, KP + "FallOff.lnA");
    t.fo_beta   = read_list<double>(ptree, KP + "FallOff.Beta");
    t.fo_EoverR = read_list<double>(ptree, KP + "FallOff.E_over_R");
    for (const auto& node : ptree.get_child(KP + "FallOff.Parameters")) {
      if (node.first != "reaction")
        continue;
      std::istringstream in(node.second.get_value<std::string>());
      std::string word;
      in >> word;
      double par[5] = {0., 0., 0., 0., 0.};
      if (word == "lindemann") {
        t.fo_type.push_back(kFalloffLindemann);
      } else if (word == "troe") {
        const std::vector<double> c = read_list<double>(in);  // alpha, T***, T* [, T**]
        if (c.size() != 3 && c.size() != 4)
          throw std::runtime_error("tables_from_opensmoke: Troe needs 3 or 4 parameters");
        std::copy(c.begin(), c.end(), par);
        t.fo_type.push_back(kFalloffTroe);
      } else if (word == "sri") {
        const std::vector<double> c = read_list<double>(in);  // a, b, c [, d, e]
        if (c.size() != 3 && c.size() != 5)
          throw std::runtime_error("tables_from_opensmoke: SRI needs 3 or 5 parameters");
        std::copy(c.begin(), c.end(), par);
        if (c.size() == 3)
          par[3] = 1.;
        t.fo_type.push_back(kFalloffSRI);
      } else {
        throw unsupported("falloff type '" + word + "'");
      }
      t.fo_par.insert(t.fo_par.end(), par, par + 5);

      in >> word;
      if (word != "thirdbody")
        throw unsupported("falloff with a single third-body species (+X)");
      read_efficiencies(in, t.fo_ptr, t.fo_idx, t.fo_eff);
    }
  }

  // PLOG: one coefficient list per reaction, in the order of the index list.
  t.plog_rxn = zero_based(read_list<int>(ptree, K + "PressureLog"));
  t.plog_ptr = {0};
  t.plog_lev_ptr = {0};
  if (!t.plog_rxn.empty()) {
    std::istringstream in(text(ptree, KP + "PressureLog"));
    for (std::size_t i = 0; i < t.plog_rxn.size(); ++i)
      append_plog(read_list<double>(in), t);
  }

  return t;
}
