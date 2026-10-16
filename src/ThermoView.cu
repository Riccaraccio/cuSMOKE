#include "ThermoView.cuh"
#include "DeviceTables.h"
#include "cuCommon.cuh"

#include <stdexcept>
#include <string>

// Throws std::invalid_argument (the constructor prefixes "Thermo: ") if
//   - ns <= 0, or a table has the wrong length;
//   - any value is NaN or infinite;
//   - for some species, not T_low < T_mid < T_high, or MW <= 0.
static void validate(const ThermoTables& t) {
  if (t.ns <= 0)
    throw std::invalid_argument("number of species must be > 0");
  const std::size_t ns = static_cast<std::size_t>(t.ns);

  check_size("nasa_low", t.nasa_low, 7 * ns);
  check_size("nasa_high", t.nasa_high, 7 * ns);
  check_size("T_low", t.T_low, ns);
  check_size("T_mid", t.T_mid, ns);
  check_size("T_high", t.T_high, ns);
  check_size("MW", t.MW, ns);

  check_finite("nasa_low", t.nasa_low);
  check_finite("nasa_high", t.nasa_high);
  check_finite("T_low", t.T_low);
  check_finite("T_mid", t.T_mid);
  check_finite("T_high", t.T_high);
  check_finite("MW", t.MW);

  for (std::size_t k = 0; k < ns; ++k) {
    if (!(t.T_low[k] < t.T_mid[k] && t.T_mid[k] < t.T_high[k]))
      throw std::invalid_argument("species " + std::to_string(k)
                                  + ": need T_low < T_mid < T_high, got "
                                  + std::to_string(t.T_low[k]) + ", " + std::to_string(t.T_mid[k])
                                  + ", " + std::to_string(t.T_high[k]));
    if (!(t.MW[k] > 0.))
      throw std::invalid_argument("species " + std::to_string(k) + ": MW must be > 0");
  }
}

Thermo::Thermo(const ThermoTables& t) {
  // 1. Validate before allocating.
  try {
    validate(t);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("Thermo: ") + e.what());
  }

  // 2. Pack every table into one host buffer, recording its offset.
  std::vector<char> h;
  const std::size_t o_nasa_low  = append(h, t.nasa_low);
  const std::size_t o_nasa_high = append(h, t.nasa_high);
  const std::size_t o_T_low     = append(h, t.T_low);
  const std::size_t o_T_mid     = append(h, t.T_mid);
  const std::size_t o_T_high    = append(h, t.T_high);
  const std::size_t o_MW        = append(h, t.MW);
  bytes_ = h.size();

  // 3. One cudaMalloc, one cudaMemcpy.
  CUDA_CHECK(cudaMalloc(&d_base_, bytes_));
  CUDA_CHECK(cudaMemcpy(d_base_, h.data(), bytes_, cudaMemcpyHostToDevice));

  // 4. Sizes and typed pointers into the device buffer.
  v_.ns        = t.ns;
  v_.nasa_low  = at<double>(d_base_, o_nasa_low);
  v_.nasa_high = at<double>(d_base_, o_nasa_high);
  v_.T_low     = at<double>(d_base_, o_T_low);
  v_.T_mid     = at<double>(d_base_, o_T_mid);
  v_.T_high    = at<double>(d_base_, o_T_high);
  v_.MW        = at<double>(d_base_, o_MW);
}

Thermo::~Thermo() {
  CUDA_CHECK(cudaFree(d_base_));
}

ThermoView Thermo::view() const {
  return v_;
}

std::size_t Thermo::bytes() const {
  return bytes_;
}
