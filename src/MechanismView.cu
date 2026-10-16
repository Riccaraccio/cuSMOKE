#include "MechanismView.cuh"
#include "cuCommon.cuh"

#include <cstring>
#include <stdexcept>
#include <string>

// --- Validation ---------------------------------------------------------------
// Each check throws std::invalid_argument naming the table on the first violation.

static void fail(const std::string& msg) {
  throw std::invalid_argument("Mechanism: " + msg);
}

template <typename T>
static void check_size(const char* name, const std::vector<T>& v, std::size_t n) {
  if (v.size() != n)
    fail(std::string(name) + " has " + std::to_string(v.size()) + " entries, expected "
         + std::to_string(n));
}

// Checks a CSR pointer array over n rows (size n + 1, ptr[0] == 0,
// non-decreasing) and returns ptr[n], the number of entries it addresses.
// With nonempty = true, every row must have at least one entry.
static std::size_t check_ptr(const char* name, const std::vector<int>& ptr, std::size_t n,
                             bool nonempty = false) {
  check_size(name, ptr, n + 1);
  if (ptr[0] != 0)
    fail(std::string(name) + "[0] must be 0");
  for (std::size_t r = 0; r < n; ++r)
    if (ptr[r + 1] < ptr[r] + (nonempty ? 1 : 0))
      fail(std::string(name) + (nonempty ? " must be strictly increasing" : " must be non-decreasing")
           + " (row " + std::to_string(r) + ")");
  // ptr[0] == 0 and non-decreasing, so ptr[n] >= 0 and the cast is safe.
  return static_cast<std::size_t>(ptr[n]);
}

static void check_index(const char* name, const std::vector<int>& idx, int n) {
  for (std::size_t j = 0; j < idx.size(); ++j)
    if (idx[j] < 0 || idx[j] >= n)
      fail(std::string(name) + "[" + std::to_string(j) + "] = " + std::to_string(idx[j])
           + " is outside [0, " + std::to_string(n) + ")");
}

// One CSR table over n rows: name_ptr, species indices, one value per entry.
static void check_csr(const std::string& name, std::size_t n, int ns, const std::vector<int>& ptr,
                      const std::vector<int>& idx, const std::vector<double>& val) {
  const std::size_t nnz = check_ptr((name + "_ptr").c_str(), ptr, n);
  check_size((name + "_idx").c_str(), idx, nnz);
  check_size((name + " values").c_str(), val, nnz);
  check_index((name + "_idx").c_str(), idx, ns);
}

// A family's reaction list: indices in [0, nr), strictly increasing, and not
// already claimed by another family (family[r] records the owner).
static void check_family(const char* name, const std::vector<int>& rxn, int nr,
                         std::vector<const char*>& family) {
  check_index(name, rxn, nr);
  for (std::size_t i = 0; i < rxn.size(); ++i) {
    if (i > 0 && rxn[i] <= rxn[i - 1])
      fail(std::string(name) + " must be strictly increasing (entry " + std::to_string(i) + ")");
    if (family[rxn[i]] != nullptr)
      fail("reaction " + std::to_string(rxn[i]) + " is in both " + family[rxn[i]] + " and " + name);
    family[rxn[i]] = name;
  }
}

static void validate(const MechanismTables& t) {
  if (t.ns <= 0)
    fail("number of species must be > 0");
  if (t.nr <= 0)
    fail("number of reactions must be > 0");
  const std::size_t nr = static_cast<std::size_t>(t.nr);

  check_size("lnA", t.lnA, nr);
  check_size("beta", t.beta, nr);
  check_size("EoverR", t.EoverR, nr);
  check_csr("reac", nr, t.ns, t.reac_ptr, t.reac_idx, t.reac_nu);
  check_csr("prod", nr, t.ns, t.prod_ptr, t.prod_idx, t.prod_nu);
  check_size("reversible", t.reversible, nr);
  for (std::size_t r = 0; r < nr; ++r)
    if (t.reversible[r] != 0 && t.reversible[r] != 1)
      fail("reversible[" + std::to_string(r) + "] must be 0 or 1");

  std::vector<const char*> family(nr, nullptr);

  check_family("tb_rxn", t.tb_rxn, t.nr, family);
  check_csr("tb", t.tb_rxn.size(), t.ns, t.tb_ptr, t.tb_idx, t.tb_eff);

  const std::size_t nfo = t.fo_rxn.size();
  check_family("fo_rxn", t.fo_rxn, t.nr, family);
  check_size("fo_type", t.fo_type, nfo);
  check_size("fo_lnA", t.fo_lnA, nfo);
  check_size("fo_beta", t.fo_beta, nfo);
  check_size("fo_EoverR", t.fo_EoverR, nfo);
  check_size("fo_par", t.fo_par, 5 * nfo);
  for (std::size_t i = 0; i < nfo; ++i) {
    const double* p = &t.fo_par[5 * i];
    const std::string which = "falloff " + std::to_string(i) + " (reaction "
                              + std::to_string(t.fo_rxn[i]) + ")";
    switch (t.fo_type[i]) {
      case kFalloffLindemann:
        break;
      case kFalloffTroe:  // Fcent divides by T*** and T*
        if (p[1] == 0. || p[2] == 0.)
          fail(which + ": Troe T*** and T* must be non-zero");
        break;
      case kFalloffSRI:   // exp(-T/c)
        if (p[2] == 0.)
          fail(which + ": SRI c must be non-zero");
        break;
      default:
        fail(which + ": unknown fo_type " + std::to_string(t.fo_type[i]));
    }
  }
  check_csr("fo", nfo, t.ns, t.fo_ptr, t.fo_idx, t.fo_eff);

  const std::size_t nplog = t.plog_rxn.size();
  check_family("plog_rxn", t.plog_rxn, t.nr, family);
  const std::size_t nlev = check_ptr("plog_ptr", t.plog_ptr, nplog, /*nonempty=*/true);
  check_size("plog_lnP", t.plog_lnP, nlev);
  for (std::size_t i = 0; i < nplog; ++i)
    for (int l = t.plog_ptr[i] + 1; l < t.plog_ptr[i + 1]; ++l)
      if (!(t.plog_lnP[l] > t.plog_lnP[l - 1]))
        fail("plog_lnP must increase within PLOG " + std::to_string(i) + " (reaction "
             + std::to_string(t.plog_rxn[i]) + ")");
  const std::size_t nset = check_ptr("plog_lev_ptr", t.plog_lev_ptr, nlev, /*nonempty=*/true);
  check_size("plog_lnA", t.plog_lnA, nset);
  check_size("plog_beta", t.plog_beta, nset);
  check_size("plog_EoverR", t.plog_EoverR, nset);
}

// --- Packing ------------------------------------------------------------------

// Appends table v to the staging buffer at the next 256-byte boundary and
// returns its byte offset. Offsets and contents are produced in one place, so
// they cannot disagree.
template <typename T>
static std::size_t append(std::vector<char>& buf, const std::vector<T>& v) {
  const std::size_t off = (buf.size() + 255) / 256 * 256;
  buf.resize(off + v.size() * sizeof(T));
  if (!v.empty())
    std::memcpy(buf.data() + off, v.data(), v.size() * sizeof(T));
  return off;
}

// Typed device pointer to the table at byte offset off. The cudaMalloc base is
// 256-byte aligned and so is every offset, so the cast is correctly aligned.
// Assigning the result to a view field of another type does not compile.
template <typename T>
static const T* at(const char* base, std::size_t off) {
  return reinterpret_cast<const T*>(base + off);
}

Mechanism::Mechanism(const MechanismTables& t) {
  // 1. Validate before allocating.
  validate(t);

  // 2. Pack every table into one host buffer, recording its offset.
  std::vector<char> h;
  const std::size_t o_lnA          = append(h, t.lnA);
  const std::size_t o_beta         = append(h, t.beta);
  const std::size_t o_EoverR       = append(h, t.EoverR);
  const std::size_t o_reac_ptr     = append(h, t.reac_ptr);
  const std::size_t o_reac_idx     = append(h, t.reac_idx);
  const std::size_t o_reac_nu      = append(h, t.reac_nu);
  const std::size_t o_prod_ptr     = append(h, t.prod_ptr);
  const std::size_t o_prod_idx     = append(h, t.prod_idx);
  const std::size_t o_prod_nu      = append(h, t.prod_nu);
  const std::size_t o_reversible   = append(h, t.reversible);
  const std::size_t o_tb_rxn       = append(h, t.tb_rxn);
  const std::size_t o_tb_ptr       = append(h, t.tb_ptr);
  const std::size_t o_tb_idx       = append(h, t.tb_idx);
  const std::size_t o_tb_eff       = append(h, t.tb_eff);
  const std::size_t o_fo_rxn       = append(h, t.fo_rxn);
  const std::size_t o_fo_type      = append(h, t.fo_type);
  const std::size_t o_fo_lnA       = append(h, t.fo_lnA);
  const std::size_t o_fo_beta      = append(h, t.fo_beta);
  const std::size_t o_fo_EoverR    = append(h, t.fo_EoverR);
  const std::size_t o_fo_par       = append(h, t.fo_par);
  const std::size_t o_fo_ptr       = append(h, t.fo_ptr);
  const std::size_t o_fo_idx       = append(h, t.fo_idx);
  const std::size_t o_fo_eff       = append(h, t.fo_eff);
  const std::size_t o_plog_rxn     = append(h, t.plog_rxn);
  const std::size_t o_plog_ptr     = append(h, t.plog_ptr);
  const std::size_t o_plog_lnP     = append(h, t.plog_lnP);
  const std::size_t o_plog_lev_ptr = append(h, t.plog_lev_ptr);
  const std::size_t o_plog_lnA     = append(h, t.plog_lnA);
  const std::size_t o_plog_beta    = append(h, t.plog_beta);
  const std::size_t o_plog_EoverR  = append(h, t.plog_EoverR);
  bytes_ = h.size();

  // 3. One cudaMalloc, one cudaMemcpy.
  CUDA_CHECK(cudaMalloc(&d_base_, bytes_));
  CUDA_CHECK(cudaMemcpy(d_base_, h.data(), bytes_, cudaMemcpyHostToDevice));

  // 4. Sizes and typed pointers into the device buffer.
  v_.ns        = t.ns;
  v_.nr        = t.nr;
  v_.reac_nnz  = t.reac_ptr[t.nr];
  v_.prod_nnz  = t.prod_ptr[t.nr];
  v_.ntb       = static_cast<int>(t.tb_rxn.size());
  v_.tb_nnz    = t.tb_ptr[v_.ntb];
  v_.nfo       = static_cast<int>(t.fo_rxn.size());
  v_.fo_nnz    = t.fo_ptr[v_.nfo];
  v_.nplog     = static_cast<int>(t.plog_rxn.size());
  v_.plog_nlev = t.plog_ptr[v_.nplog];
  v_.plog_nset = t.plog_lev_ptr[v_.plog_nlev];

  v_.lnA          = at<double>(d_base_, o_lnA);
  v_.beta         = at<double>(d_base_, o_beta);
  v_.EoverR       = at<double>(d_base_, o_EoverR);
  v_.reac_ptr     = at<int>(d_base_, o_reac_ptr);
  v_.reac_idx     = at<int>(d_base_, o_reac_idx);
  v_.reac_nu      = at<double>(d_base_, o_reac_nu);
  v_.prod_ptr     = at<int>(d_base_, o_prod_ptr);
  v_.prod_idx     = at<int>(d_base_, o_prod_idx);
  v_.prod_nu      = at<double>(d_base_, o_prod_nu);
  v_.reversible   = at<int>(d_base_, o_reversible);
  v_.tb_rxn       = at<int>(d_base_, o_tb_rxn);
  v_.tb_ptr       = at<int>(d_base_, o_tb_ptr);
  v_.tb_idx       = at<int>(d_base_, o_tb_idx);
  v_.tb_eff       = at<double>(d_base_, o_tb_eff);
  v_.fo_rxn       = at<int>(d_base_, o_fo_rxn);
  v_.fo_type      = at<int>(d_base_, o_fo_type);
  v_.fo_lnA       = at<double>(d_base_, o_fo_lnA);
  v_.fo_beta      = at<double>(d_base_, o_fo_beta);
  v_.fo_EoverR    = at<double>(d_base_, o_fo_EoverR);
  v_.fo_par       = at<double>(d_base_, o_fo_par);
  v_.fo_ptr       = at<int>(d_base_, o_fo_ptr);
  v_.fo_idx       = at<int>(d_base_, o_fo_idx);
  v_.fo_eff       = at<double>(d_base_, o_fo_eff);
  v_.plog_rxn     = at<int>(d_base_, o_plog_rxn);
  v_.plog_ptr     = at<int>(d_base_, o_plog_ptr);
  v_.plog_lnP     = at<double>(d_base_, o_plog_lnP);
  v_.plog_lev_ptr = at<int>(d_base_, o_plog_lev_ptr);
  v_.plog_lnA     = at<double>(d_base_, o_plog_lnA);
  v_.plog_beta    = at<double>(d_base_, o_plog_beta);
  v_.plog_EoverR  = at<double>(d_base_, o_plog_EoverR);
}

Mechanism::~Mechanism() {
  CUDA_CHECK(cudaFree(d_base_));
}

MechanismView Mechanism::view() const {
  return v_;
}

std::size_t Mechanism::bytes() const {
  return bytes_;
}
