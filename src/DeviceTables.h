#pragma once
// Shared plumbing for classes that own read-only device tables (Mechanism,
// Thermo): validating host tables and packing them into one device buffer.
// Host-only, no CUDA.
//
// Validation helpers throw std::invalid_argument with a message naming the
// table; the owning class adds its own prefix ("Mechanism: ", "Thermo: ").

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// --- Packing ------------------------------------------------------------------

// Appends table v to the staging buffer at the next 256-byte boundary and
// returns its byte offset. Offsets and contents are produced in one place, so
// they cannot disagree.
template <typename T>
std::size_t append(std::vector<char>& buf, const std::vector<T>& v) {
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
const T* at(const char* base, std::size_t off) {
  return reinterpret_cast<const T*>(base + off);
}

// --- Validation ---------------------------------------------------------------

template <typename T>
void check_size(const char* name, const std::vector<T>& v, std::size_t n) {
  if (v.size() != n)
    throw std::invalid_argument(std::string(name) + " has " + std::to_string(v.size())
                                + " entries, expected " + std::to_string(n));
}

// Checks a CSR pointer array over n rows (size n + 1, ptr[0] == 0,
// non-decreasing) and returns ptr[n], the number of entries it addresses.
// With nonempty = true, every row must have at least one entry.
inline std::size_t check_ptr(const char* name, const std::vector<int>& ptr, std::size_t n,
                             bool nonempty = false) {
  check_size(name, ptr, n + 1);
  if (ptr[0] != 0)
    throw std::invalid_argument(std::string(name) + "[0] must be 0");
  for (std::size_t r = 0; r < n; ++r)
    if (ptr[r + 1] < ptr[r] + (nonempty ? 1 : 0))
      throw std::invalid_argument(std::string(name)
                                  + (nonempty ? " must be strictly increasing"
                                              : " must be non-decreasing")
                                  + " (row " + std::to_string(r) + ")");
  // ptr[0] == 0 and non-decreasing, so ptr[n] >= 0 and the cast is safe.
  return static_cast<std::size_t>(ptr[n]);
}

// Every index in [0, n).
inline void check_index(const char* name, const std::vector<int>& idx, int n) {
  for (std::size_t j = 0; j < idx.size(); ++j)
    if (idx[j] < 0 || idx[j] >= n)
      throw std::invalid_argument(std::string(name) + "[" + std::to_string(j) + "] = "
                                  + std::to_string(idx[j]) + " is outside [0, "
                                  + std::to_string(n) + ")");
}

// No NaN or infinity (a bad parse would otherwise reach the kernels silently).
inline void check_finite(const char* name, const std::vector<double>& v) {
  for (std::size_t j = 0; j < v.size(); ++j)
    if (!std::isfinite(v[j]))
      throw std::invalid_argument(std::string(name) + "[" + std::to_string(j)
                                  + "] is not finite");
}
