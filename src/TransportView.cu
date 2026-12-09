#include "TransportView.cuh"
#include "DeviceTables.h"
#include "cuCommon.cuh"

#include <stdexcept>
#include <string>

// Throws std::invalid_argument (prefixed "Transport: ") if
//   - ns <= 0, or a table has the wrong length;
//   - any value is NaN or infinite, or some MW <= 0;
//   - the light species are not ascending indices in [0, ns);
//   - the binary-diffusion fits are not symmetric.
static void validate(const TransportTables& t) {
  if (t.ns <= 0)
    throw std::invalid_argument("number of species must be > 0");
  const std::size_t ns = static_cast<std::size_t>(t.ns);
  const std::size_t nl = t.light.size();

  check_size("MW", t.MW, ns);
  check_size("lambda_fit", t.lambda_fit, 4 * ns);
  check_size("diff_fit", t.diff_fit, 4 * ns * ns);
  check_size("teta_fit", t.teta_fit, 4 * nl * ns);
  check_finite("MW", t.MW);
  check_finite("lambda_fit", t.lambda_fit);
  check_finite("diff_fit", t.diff_fit);
  check_finite("teta_fit", t.teta_fit);
  check_index("light", t.light, t.ns);

  for (std::size_t k = 0; k < ns; ++k)
    if (!(t.MW[k] > 0.))
      throw std::invalid_argument("species " + std::to_string(k) + ": MW must be > 0");
  for (std::size_t l = 1; l < nl; ++l)
    if (t.light[l] <= t.light[l - 1])
      throw std::invalid_argument("light species must be ascending");
  for (std::size_t m = 0; m < 4; ++m)
    for (std::size_t k = 0; k < ns; ++k)
      for (std::size_t j = k + 1; j < ns; ++j)
        if (t.diff_fit[m * ns * ns + k * ns + j] != t.diff_fit[m * ns * ns + j * ns + k])
          throw std::invalid_argument("diff_fit is not symmetric at (" + std::to_string(k) + ", "
                                      + std::to_string(j) + ")");
}

Transport::Transport(const TransportTables& t) {
  try {
    validate(t);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("Transport: ") + e.what());
  }

  std::vector<char> h;
  const std::size_t o_MW = append(h, t.MW);
  const std::size_t o_lambda = append(h, t.lambda_fit);
  const std::size_t o_diff = append(h, t.diff_fit);
  const std::size_t o_light = append(h, t.light);
  const std::size_t o_teta = append(h, t.teta_fit);
  bytes_ = h.size();

  CUDA_CHECK(cudaMalloc(&d_base_, bytes_));
  CUDA_CHECK(cudaMemcpy(d_base_, h.data(), bytes_, cudaMemcpyHostToDevice));

  v_.ns = t.ns;
  v_.nl = t.nl();
  v_.MW = at<double>(d_base_, o_MW);
  v_.lambda_fit = at<double>(d_base_, o_lambda);
  v_.diff_fit = at<double>(d_base_, o_diff);
  v_.light = at<int>(d_base_, o_light);
  v_.teta_fit = at<double>(d_base_, o_teta);
}

Transport::~Transport() {
  cuda_free_noexit(d_base_);
}
