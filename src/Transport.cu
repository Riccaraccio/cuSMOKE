// GPU transport properties (Phase 2). Interface and outputs: Transport.cuh.
// Formulas: TransportTables.h; device functions: TransportDevice.cuh.
//
// Kernels, in launch order:
//   transport_prep    warp per state: X from Y, the shifted mole fractions
//                     x' = (X + 1e-14) / (1 + 1e-14 ns) and MW' = sum x' MW
//                     (OpenSMOKE++'s gammaMix), lambda, theta
//   diffusion_state   block per state not in a run: S_k = sum_j x'_j / D_kj,
//                     1/D_kj on the fly
//   diffusion_matrix  per run of equal (T, P): the matrix 1/D_kj, once
//   diffusion_gemm    per run: S = (1/D) x', a 64 x 64 tiled matrix product
//   diffusion_finish  gamma_k = (MW' - x'_k MW_k) / (MW' S_k)
//
// Bitwise paths. diffusion_state accumulates S_k = fma(x'_j, 1/D_jk, S_k) for
// j = 0, 1, ..., ns-1; diffusion_gemm accumulates fma(A_jk, x'_j, S_k) in the
// same order (j-tiles ascending, j ascending inside a tile; the padding past
// ns adds fma(0, 0, S_k) = S_k). A_jk is written by diffusion_matrix from the
// same coefficients with the same inv_diffusivity, and fma is symmetric in its
// two factors, so the two paths give the same bits. Everything else is one
// kernel for every state. A state's outputs are therefore a function of the
// state alone: the flame can mix results of different batches (residual and
// Jacobian) as the CPU code mixes calls of the same map.
#include "Transport.cuh"
#include "TransportDevice.cuh"
#include "cuCommon.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

using namespace transport_device;

namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("transport_properties: ") + what + ": "
                             + cudaGetErrorString(e));
}

constexpr int kPrepThreads = 128;   // 4 warps, a warp per state
constexpr int kStateThreads = 128;  // per state, threads over k
constexpr int kRowThreads = 128;    // diffusion_matrix, threads over j
constexpr int kTile = 64;           // diffusion_gemm: 64 species x 64 states per block
constexpr int kTileJ = 16;          // j per shared-memory stage
constexpr int kGemmThreads = 256;   // 16 x 16 threads, 4 x 4 outputs each

__global__ void __launch_bounds__(kPrepThreads)
    transport_prep(TransportView tv, int n, const double* __restrict__ y, double* __restrict__ xc,
                   double* __restrict__ mwc, double* __restrict__ lambda, double* __restrict__ teta) {
  const int lane = threadIdx.x & 31;
  const long long s = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (s >= n)
    return;  // the whole warp: s is uniform over it
  const int ns = tv.ns;
  const double* ys = y + s * (ns + 1);
  const double T = ys[ns];

  // MW = 1 / sum Y_k/MW_k, X_k = MW Y_k / MW_k (ThermodynamicsMap's
  // MoleFractions_From_MassFractions, Y as given)
  double inv = 0.;
  for (int k = lane; k < ns; k += 32)
    inv += ys[k] / tv.MW[k];
  const double mw = 1. / warp_sum(inv);

  const double sum_threshold = 1. + x_threshold * static_cast<double>(ns);
  const LogT p = log_powers(T);
  double* xs = xc + s * ns;
  double m = 0., s1 = 0., s2 = 0.;
  for (int k = lane; k < ns; k += 32) {
    const double X = mw * ys[k] / tv.MW[k];
    const double x = (X + x_threshold) / sum_threshold;
    xs[k] = x;
    m += x * tv.MW[k];
    const double lk = exp(cubic(tv.lambda_fit + k, ns, p.L, p.L2, p.L3));
    s1 += X * lk;
    s2 += X / lk;
  }
  m = warp_sum(m);
  s1 = warp_sum(s1);
  s2 = warp_sum(s2);
  if (lane == 0) {
    mwc[s] = m;
    lambda[s] = 0.5 * (s1 + 1. / s2);  // lambdaMix (Mathur, Todor, Saxena)
  }

  // theta_i = sum_j theta_ij(T) X_i X_j for the light species i (tetaMix)
  if (teta != nullptr) {
    const double T2 = T * T, T3 = T * T2;
    const std::size_t stride = static_cast<std::size_t>(tv.nl) * ns;
    for (int l = 0; l < tv.nl; ++l) {
      const int i = tv.light[l];
      const double Xi = mw * ys[i] / tv.MW[i];
      double t = 0.;
      for (int j = lane; j < ns; j += 32) {
        const double Xj = mw * ys[j] / tv.MW[j];
        t += cubic(tv.teta_fit + static_cast<std::size_t>(l) * ns + j, stride, T, T2, T3) * Xi
             * Xj;
      }
      t = warp_sum(t);
      if (lane == 0)
        teta[s * tv.nl + l] = t;
    }
  }
}

__global__ void __launch_bounds__(kStateThreads)
    diffusion_state(TransportView tv, const int* __restrict__ states, const double* __restrict__ y,
                    const double* __restrict__ P, const double* __restrict__ xc,
                    double* __restrict__ S) {
  extern __shared__ double xs_sh[];
  const int ns = tv.ns;
  const long long s = states[blockIdx.x];
  for (int j = threadIdx.x; j < ns; j += blockDim.x)
    xs_sh[j] = xc[s * ns + j];
  __syncthreads();
  const LogT p = log_powers(y[s * (ns + 1) + ns]);
  const double P_bar = P[s] / 100000.;
  for (int k = threadIdx.x; k < ns; k += blockDim.x) {
    double acc = 0.;
    for (int j = 0; j < ns; ++j)
      acc = __fma_rn(xs_sh[j], inv_diffusivity(tv, j, k, p, P_bar), acc);
    S[s * ns + k] = acc;
  }
}

// Block (row k, run g): A_g[k][j] for every j.
__global__ void __launch_bounds__(kRowThreads)
    diffusion_matrix(TransportView tv, const int* __restrict__ first, const double* __restrict__ y,
                     const double* __restrict__ P, double* __restrict__ A) {
  const int ns = tv.ns;
  const int k = blockIdx.x;
  const long long s = first[blockIdx.y];
  const LogT p = log_powers(y[s * (ns + 1) + ns]);
  const double P_bar = P[s] / 100000.;
  double* row = A + (static_cast<std::size_t>(blockIdx.y) * ns + k) * ns;
  for (int j = threadIdx.x; j < ns; j += blockDim.x)
    row[j] = inv_diffusivity(tv, k, j, p, P_bar);
}

// Block (tile t, species block): S[s][k] for k in [k0, k0 + 64), s in
// [t.s0, t.s1), t's run matrix A_g (symmetric: A[j][k] read for A[k][j]).
// Thread (tx, ty) holds k = k0 + ty + 16 i, s = s0 + tx + 16 q, i, q < 4.
__global__ void __launch_bounds__(kGemmThreads)
    diffusion_gemm(int ns, const double* __restrict__ A, const int4* __restrict__ tiles,
                   const double* __restrict__ xc, double* __restrict__ S) {
  __shared__ double As[kTileJ][kTile];
  __shared__ double Bs[kTileJ][kTile + 1];  // +1: the transposing store hits distinct banks
  const int4 t = tiles[blockIdx.x];         // x: run (chunk-local), y: s0, z: s1
  const int k0 = blockIdx.y * kTile;
  const double* Ag = A + static_cast<std::size_t>(t.x) * ns * ns;
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  double acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int q = 0; q < 4; ++q)
      acc[i][q] = 0.;

  for (int j0 = 0; j0 < ns; j0 += kTileJ) {
#pragma unroll
    for (int r = 0; r < kTileJ * kTile / kGemmThreads; ++r) {
      const int e = threadIdx.x + kGemmThreads * r;
      {
        const int jj = e / kTile, kk = e % kTile;
        const int j = j0 + jj, k = k0 + kk;
        As[jj][kk] = (j < ns && k < ns) ? Ag[static_cast<std::size_t>(j) * ns + k] : 0.;
      }
      {
        const int ss = e / kTileJ, jj = e % kTileJ;
        const int s = t.y + ss, j = j0 + jj;
        Bs[jj][ss] = (s < t.z && j < ns) ? xc[static_cast<std::size_t>(s) * ns + j] : 0.;
      }
    }
    __syncthreads();
#pragma unroll
    for (int jj = 0; jj < kTileJ; ++jj) {
      double a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        a[i] = As[jj][ty + 16 * i];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        b[q] = Bs[jj][tx + 16 * q];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          acc[i][q] = __fma_rn(a[i], b[q], acc[i][q]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int s = t.y + tx + 16 * q;
    if (s >= t.z)
      continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int k = k0 + ty + 16 * i;
      if (k < ns)
        S[static_cast<std::size_t>(s) * ns + k] = acc[i][q];
    }
  }
}

// gamma_k = (MW' - x'_k MW_k) / (MW' S_k), in place over S (gammaMix).
__global__ void diffusion_finish(TransportView tv, long long total, const double* __restrict__ xc,
                                 const double* __restrict__ mwc, double* __restrict__ gamma) {
  const int ns = tv.ns;
  for (long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += static_cast<long long>(gridDim.x) * blockDim.x) {
    const double m = mwc[e / ns];
    gamma[e] = (m - xc[e] * tv.MW[e % ns]) / (m * gamma[e]);
  }
}

int blocks_for(long long work, int threads) {
  return static_cast<int>(std::min<long long>((work + threads - 1) / threads, 1 << 20));
}

}  // namespace

TransportWorkspace::~TransportWorkspace() {
  for (void* p : p_)
    if (p)
      cuda_free_noexit(p);
}

std::size_t TransportWorkspace::device_bytes() const {
  std::size_t b = 0;
  for (std::size_t x : bytes_)
    b += x;
  return b;
}

template <class T>
T* TransportWorkspace::grow(int which, std::size_t count) {
  const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
  if (bytes > bytes_[which]) {
    if (p_[which])
      cuda_free_noexit(p_[which]);
    p_[which] = nullptr;
    bytes_[which] = 0;
    check(cudaMalloc(&p_[which], bytes), "cudaMalloc");
    bytes_[which] = bytes;
  }
  return static_cast<T*>(p_[which]);
}

void transport_properties(const TransportView& tv, int n, const double* y_d, const double* P_d,
                          const double* y_h, const double* P_h, double* lambda_d, double* gamma_d,
                          double* teta_d, TransportWorkspace& ws, int group_min,
                          std::size_t matrix_bytes) {
  ws.groups = ws.grouped_states = ws.single_states = 0;
  if (n <= 0)
    return;
  const int ns = tv.ns;
  const std::size_t nv = static_cast<std::size_t>(ns) + 1;
  if (static_cast<std::size_t>(ns) * sizeof(double) > 48 * 1024)
    throw std::runtime_error("transport_properties: more than 6144 species");

  // Runs of bitwise equal (T, P): the matrix path for those of group_min or more
  std::vector<int> first, singles;
  std::vector<int4> tiles;
  std::vector<int> tile_begin;  // per run, its first tile
  for (int s = 0; s < n;) {
    const double T = y_h[s * nv + ns], P = P_h[s];
    int e = s + 1;
    while (e < n && y_h[e * nv + ns] == T && P_h[e] == P)
      ++e;
    if (e - s >= std::max(group_min, 1)) {
      tile_begin.push_back(static_cast<int>(tiles.size()));
      first.push_back(s);
      for (int s0 = s; s0 < e; s0 += kTile)
        tiles.push_back(make_int4(0, s0, std::min(e, s0 + kTile), 0));  // x set per chunk
      ws.grouped_states += e - s;
    } else {
      for (int i = s; i < e; ++i)
        singles.push_back(i);
    }
    s = e;
  }
  tile_begin.push_back(static_cast<int>(tiles.size()));
  const int ngroups = static_cast<int>(first.size());
  ws.groups = ngroups;
  ws.single_states = static_cast<int>(singles.size());

  // Runs per chunk of matrices: within matrix_bytes, and within grid.y's limit
  const std::size_t per_group = static_cast<std::size_t>(ns) * ns * sizeof(double);
  const int gchunk = static_cast<int>(
      std::max<std::size_t>(1, std::min<std::size_t>(matrix_bytes / per_group, 65535)));
  for (int g = 0; g < ngroups; ++g)
    for (int t = tile_begin[g]; t < tile_begin[g + 1]; ++t)
      tiles[t].x = g % gchunk;

  double* xc = ws.grow<double>(0, static_cast<std::size_t>(n) * ns);
  double* mwc = ws.grow<double>(1, n);
  int* singles_d = singles.empty() ? nullptr : ws.grow<int>(2, singles.size());
  double* A = ngroups ? ws.grow<double>(3, static_cast<std::size_t>(std::min(gchunk, ngroups)) * ns * ns)
                      : nullptr;
  int* first_d = ngroups ? ws.grow<int>(4, first.size()) : nullptr;
  int4* tiles_d = ngroups ? ws.grow<int4>(5, tiles.size()) : nullptr;
  if (!singles.empty())
    check(cudaMemcpy(singles_d, singles.data(), sizeof(int) * singles.size(),
                     cudaMemcpyHostToDevice),
          "copy states");
  if (ngroups) {
    check(cudaMemcpy(first_d, first.data(), sizeof(int) * first.size(), cudaMemcpyHostToDevice),
          "copy runs");
    check(cudaMemcpy(tiles_d, tiles.data(), sizeof(int4) * tiles.size(), cudaMemcpyHostToDevice),
          "copy tiles");
  }

  transport_prep<<<blocks_for(32LL * n, kPrepThreads), kPrepThreads>>>(tv, n, y_d, xc, mwc,
                                                                         lambda_d, teta_d);
  check(cudaGetLastError(), "transport_prep");

  if (!singles.empty()) {
    diffusion_state<<<static_cast<unsigned>(singles.size()), kStateThreads,
                      sizeof(double) * ns>>>(tv, singles_d, y_d, P_d, xc, gamma_d);
    check(cudaGetLastError(), "diffusion_state");
  }

  for (int g0 = 0; g0 < ngroups; g0 += gchunk) {
    const int gc = std::min(gchunk, ngroups - g0);
    diffusion_matrix<<<dim3(ns, gc), kRowThreads>>>(tv, first_d + g0, y_d, P_d, A);
    check(cudaGetLastError(), "diffusion_matrix");
    const int t0 = tile_begin[g0], t1 = tile_begin[g0 + gc];
    diffusion_gemm<<<dim3(t1 - t0, (ns + kTile - 1) / kTile), kGemmThreads>>>(ns, A, tiles_d + t0,
                                                                              xc, gamma_d);
    check(cudaGetLastError(), "diffusion_gemm");
  }

  const long long total = static_cast<long long>(n) * ns;
  diffusion_finish<<<blocks_for(total, 256), 256>>>(tv, total, xc, mwc, gamma_d);
  check(cudaGetLastError(), "diffusion_finish");
}
