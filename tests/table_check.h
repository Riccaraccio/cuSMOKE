#pragma once
// Test helpers for device tables: read a table back THROUGH A KERNEL and
// compare it bit for bit. No CUDA types here, so host-only test code (.cpp,
// e.g. the translation unit that includes OpenSMOKE++) can use it.
// copy_back and round_trip_all are implemented in table_check.cu.

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct MechanismTables;
struct MechanismView;
struct ThermoTables;
struct ThermoView;

// Launches a copy kernel from d_table (a device pointer, e.g. a MechanismView
// field) into a fresh device buffer and downloads the result. n == 0 returns
// an empty vector without touching the device.
std::vector<double> copy_back(const double* d_table, std::size_t n);
std::vector<int>    copy_back(const int* d_table, std::size_t n);

// Bit for bit: a copy must preserve every byte (including -0.0 and NaN payloads,
// which == would not distinguish). Prints the first differing index.
template <typename T>
bool same(const char* name, const std::vector<T>& got, const std::vector<T>& want) {
  std::size_t i = 0;
  while (i < got.size() && i < want.size() && std::memcmp(&got[i], &want[i], sizeof(T)) == 0)
    ++i;
  if (i == got.size() && i == want.size())
    return true;
  std::fprintf(stderr, "FAIL %s: differs at index %zu (sizes %zu, expected %zu)\n",
               name, i, got.size(), want.size());
  return false;
}

// The device table a kernel would read, against the host table it came from.
template <typename T>
bool round_trip(const char* name, const T* d_table, const std::vector<T>& want) {
  return same(name, copy_back(d_table, want.size()), want);
}

// round_trip over every table of a view, so a table added to the view and
// listed here is checked by every test that uploads tables.
bool round_trip_all(const MechanismView& v, const MechanismTables& t);
bool round_trip_all(const ThermoView& v, const ThermoTables& t);

// Applies edit to t, builds Owner (Mechanism, Thermo) from it, and expects
// std::invalid_argument whose message contains `expect`. Returns false, after
// printing why, if the tables are accepted or the message is wrong.
template <typename Owner, typename Tables, typename Edit>
bool rejects(const char* what, const std::string& expect, Tables t, Edit edit) {
  edit(t);
  try {
    Owner o(t);
    std::fprintf(stderr, "FAIL %s: accepted\n", what);
    return false;
  } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find(expect) != std::string::npos)
      return true;
    std::fprintf(stderr, "FAIL %s: message \"%s\" does not mention \"%s\"\n", what, e.what(),
                 expect.c_str());
    return false;
  }
}

inline bool same_count(const char* name, int got, std::size_t want) {
  if (got >= 0 && static_cast<std::size_t>(got) == want)
    return true;
  std::fprintf(stderr, "FAIL view.%s = %d, expected %zu\n", name, got, want);
  return false;
}
