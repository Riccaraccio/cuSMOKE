// GPU side of kinetics_eval.h: BatchState upload, formation_rates, download.
#include "kinetics_eval.h"
#include "BatchState.cuh"
#include "Kinetics.cuh"
#include "cuCommon.cuh"
#include <cstddef>

KineticsResults eval_kinetics(const MechanismView& m, const ThermoView& th,
                              const std::vector<double>& T, const std::vector<double>& P,
                              const std::vector<double>& Y) {
  const int n = static_cast<int>(T.size());
  KineticsResults r;
  if (n == 0)
    return r;
  const std::size_t nr = m.nr, ns = m.ns;

  BatchState bs(n, m.ns);
  bs.upload(T.data(), P.data(), Y.data());
  const BatchView b = bs.view();

  // q_out is [nr * ld], reaction-major like the other SoA rows.
  double* d_q = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, nr * b.ld * sizeof(double)));
  formation_rates(b, m, th, d_q);

  r.wdot.resize(n * ns);
  r.Q.resize(n);
  bs.download(r.wdot.data(), r.Q.data());   // synchronizes: reports execution errors

  std::vector<double> q_soa(nr * b.ld);
  CUDA_CHECK(cudaMemcpy(q_soa.data(), d_q, q_soa.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_q));

  // Reaction-major (r*ld + s) to state-major (s*nr + r), real states only.
  r.q.resize(n * nr);
  for (std::size_t s = 0; s < static_cast<std::size_t>(n); ++s)
    for (std::size_t j = 0; j < nr; ++j)
      r.q[s * nr + j] = q_soa[j * b.ld + s];
  return r;
}
