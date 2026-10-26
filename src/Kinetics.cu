// Rates of progress, formation rates and heat release on the GPU (M1.4-M1.5).
// Interface: Kinetics.cuh. Formulas: KineticsDevice.cuh. Layout: docs/layout.md,
// "Kinetics evaluation".
//
// Thread-per-state (guide ch. 9): thread s evaluates every reaction for state
// s, so all lanes of a warp are on the same reaction at the same time. Table
// reads are warp-uniform, and branches on the reaction family never diverge.
#include "Kinetics.cuh"
#include "KineticsDevice.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <cstdint>   // SIZE_MAX
#include <stdexcept>

// OpenSMOKE++'s gas constant (PhysicalConstants::R_J_kmol): every c and Kc
// depends on it, so it must match the reference exactly.
constexpr double R_kmol_K = 8314.4621;   // J/(kmol K)

// MaxNs sizes the per-thread arrays (local memory, 3 * 8 * MaxNs bytes per
// thread); the loops run to b.ns <= MaxNs. See formation_rates for the sizes.
template <int MaxNs>
__global__ void formation_rates_kernel(BatchView b, MechanismView m, ThermoView th, double* q_out) {
  const std::size_t s = blockIdx.x * blockDim.x + threadIdx.x;

  if (s >= b.n) return;

  // --- A. Per-state setup, once ---------------------------------------------
  // Everything the reaction loop needs that does not depend on the reaction.
  const double T = b.T[s];
  const TemperatureTerms tt  = temperature_terms(T);   // T, 1/T, ln T
  const double P = b.P[s];
  const double lnP = log(P);                             // PLOG interpolation
  const double ln_Patm_over_RT = log(101325/(R_kmol_K*T)); // Kc: (P_atm/RT)^dn
  const int ns = b.ns;
  const int ld = b.ld;

  // Per-thread state: concentrations [kmol/m^3], g/RT, and the wdot accumulator.
  double c[MaxNs], g[MaxNs], wdot[MaxNs];

  // c_k = rho Y_k / MW_k, with rho = P MW_mix / (R T) and 1/MW_mix = sum Y_k/MW_k.
  double invMWmix = 0.;
  for (int k=0; k<ns; k++) {
    invMWmix += b.Y[(std::size_t)k*ld + s]/th.MW[k];
  }

  double rho = P/(R_kmol_K*T*invMWmix);

  double c_tot = 0.;
  for (int k=0; k<ns; k++) {
    c[k] = rho*b.Y[(std::size_t)k*ld + s]/th.MW[k];
    c_tot += c[k];

    g[k] = g_over_RT(th, k, tt);   // once per species, reused by every reversible reaction
    wdot[k] = 0.;
  }

  // --- B. Loop over reactions ------------------------------------------------
  // Each reaction is finished (k, q, scatter) before the next one starts, so
  // no per-reaction array is needed. The family tables list their reactions in
  // increasing order, so one counter per family points at the next entry:
  // the reaction r is in a family exactly when *_rxn[counter] == r.
  int itb = 0, ifo = 0, ipl = 0;
  for (int r=0; r<m.nr; r++) {

    // B1. Effective rate constant. For falloff reactions this is k0 (LOW);
    // for PLOG reactions it is replaced below.
    double k = forward_rate_constant(m.lnA[r], m.beta[r], m.EoverR[r], tt);

    if (itb < m.ntb && m.tb_rxn[itb] == r) { //third body reactions
      k *= efficiency_sum(m.tb_ptr, m.tb_idx, m.tb_eff, itb, c, c_tot);
      itb++;
    } else if (ifo < m.nfo && m.fo_rxn[ifo] == r) { //falloff reactions
      double kinf =  forward_rate_constant(m.fo_lnA[ifo], m.fo_beta[ifo], m.fo_EoverR[ifo], tt);
      double M = efficiency_sum(m.fo_ptr, m.fo_idx, m.fo_eff, ifo, c, c_tot);
      double Pr = reduced_pressure(k, M, kinf);
      const double* par = m.fo_par + 5*ifo;

      double F = 1.;   // Lindemann
      if (m.fo_type[ifo] == kFalloffTroe)      F = troe_F(Pr, tt, par);
      else if (m.fo_type[ifo] == kFalloffSRI)  F = sri_F(Pr, tt, par);

      k = falloff_k(kinf, Pr, F);
      ifo++;
    } else if (ipl < m.nplog && m.plog_rxn[ipl] == r) { //PLOG reactions
      k = plog_k(m, ipl, tt, lnP);
      ipl++;
    }

    // B2. Rate of progress q = k (prod c^nu' - prod c^nu'' / Kc) [kmol/m^3/s].
    // The reverse term uses the effective k, after the family corrections.
    double fwd = conc_product(m.reac_ptr, m.reac_idx, m.reac_nu, r, c);

    double rev = 0;
    if (m.reversible[r]) {
      double dg = stoich_dot(m.prod_ptr, m.prod_idx, m.prod_nu, r, g)
                - stoich_dot(m.reac_ptr, m.reac_idx, m.reac_nu, r, g);
      double dn = nu_sum(m.prod_ptr, m.prod_nu, r)
                - nu_sum(m.reac_ptr, m.reac_nu, r);
      rev = inv_equilibrium_constant(dg, dn, ln_Patm_over_RT)
          * conc_product(m.prod_ptr, m.prod_idx, m.prod_nu, r, c);
    }
    double q = k*(fwd - rev);

    // Per-reaction output for validation only (nullptr in production; the
    // test is the same for every lane).
    if (q_out != nullptr)
      q_out[(std::size_t)r*b.ld + s] = q;

    // B3. Scatter into this thread's wdot: reactants consumed, products formed.
    // wdot belongs to this thread alone, so no atomics.
    for (int j=m.reac_ptr[r]; j<m.reac_ptr[r+1]; j++) {
      wdot[m.reac_idx[j]] -= m.reac_nu[j]*q;
    }
    for (int j=m.prod_ptr[r]; j<m.prod_ptr[r+1]; j++) {
      wdot[m.prod_idx[j]] += m.prod_nu[j]*q;
    }
  }

  // --- C. Outputs ------------------------------------------------------------
  // wdot [kmol/m^3/s] and Q = -sum_k wdot_k h_k [W/m^3], positive when
  // exothermic (OpenSMOKE++'s HeatRelease). h/RT is recomputed here rather
  // than kept in a fourth per-thread array.
  double Qs = 0;
  for (int k=0; k<ns; k++) {
    b.wdot[(std::size_t)k*b.ld + s] = wdot[k];
    Qs -= wdot[k]*h_over_RT(th, k, tt);
  }
  b.Q[s] = Qs*R_kmol_K*T;
}

// Block size for n states of one kernel instance, from the occupancy API and
// the SM count, never a hard-coded value (guide ch. 9).
//
// The occupancy API alone returns the block b0 with the most resident threads
// per SM, but ignores how the grid spreads over the SMs. For the 621-species
// instance on sm_75, b0 = 768 is one block per SM: N = 16384 is 22 blocks on
// 16 SMs, and the last 6 run while 10 SMs idle (Nsight: SM active cycles 67%
// of elapsed). Blocks go to SMs whole, so the busiest SM gets ceil(grid/SMs)
// of them. Among the block sizes that keep b0's resident threads per SM, take
// the one that puts the fewest threads on the busiest SM; on ties the largest.
template <class Kernel>
int block_size_for(Kernel kernel, std::size_t n) {
  int dev, sms, warp;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev));

  int min_grid, b0, per_sm0;   // min_grid (grid that fills the GPU once) is not used
  CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&min_grid, &b0, kernel, 0, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm0, kernel, b0, 0));
  const int resident = per_sm0*b0;   // threads per SM at full occupancy

  int best = b0;
  std::size_t best_load = SIZE_MAX;
  for (int block = b0; block >= warp; block -= warp) {
    int per_sm;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, 0));
    if (per_sm*block < resident) continue;   // would lower occupancy
    const std::size_t grid = (n + block - 1)/block;
    const std::size_t load = (grid + sms - 1)/sms*block;   // threads on the busiest SM
    if (load < best_load) { best_load = load; best = block; }
  }
  return best;
}

// Launches one instance (each has its own stack size, hence its own block).
template<int MaxNs>
void launch_rates (const BatchView&b, const MechanismView&m, const ThermoView& th, double* q_out) {
  const int block = block_size_for(formation_rates_kernel<MaxNs>, b.n);
  const int grid = (b.n + block - 1)/block;   // one thread per state
  formation_rates_kernel<MaxNs><<<grid, block>>>(b, m, th, q_out);
  CUDA_CHECK(cudaGetLastError());
}

// Picks the smallest compiled MaxNs >= ns: template arguments are fixed at
// compile time, ns is known only at run time.
void formation_rates (const BatchView& b, const MechanismView& m, const ThermoView& th,
                      double* q_out)
{
  if (b.n == 0)
    return;

  if      (b.ns <=   32) launch_rates<32>(b, m, th, q_out);
  else if (b.ns <=   64) launch_rates<64> (b, m, th, q_out);
  else if (b.ns <=  128) launch_rates<128>(b, m, th, q_out);
  else if (b.ns <=  256) launch_rates<256>(b, m, th, q_out);
  else if (b.ns <=  640) launch_rates<640>(b, m, th, q_out);
  else throw std::invalid_argument("too many species");

}
