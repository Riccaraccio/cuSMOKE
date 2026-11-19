// Option A's batch kernels, warp-per-state (WarpBatch.cuh). Written at the
// user's request, 2026-11-17. A kernel per operation, templated on the lanes
// per state G; group w of the grid takes states w, w + groups, ... (the work
// per state is the same for every state of one call, so no queue).
#include "WarpBatch.cuh"
#include "WarpStateDevice.cuh"
#include "cuCommon.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ws = warp_state;

namespace {

constexpr int kWarpsPerBlock = 4;  // at most; fewer if shared memory is short

// The group of this thread, its index in the block and in the grid, and the
// number of groups of the grid.
template <int G>
struct Group {
  ws::Lanes<G> ln;
  int in_block;
  std::size_t index, count;

  __device__ static Group here() {
    Group g;
    g.ln = ws::Lanes<G>::of(threadIdx.x);
    g.in_block = threadIdx.x / G;
    const int per_block = blockDim.x / G;
    g.index = (std::size_t)blockIdx.x * per_block + g.in_block;
    g.count = (std::size_t)gridDim.x * per_block;
    return g;
  }
};

// Shared per group: c, g [ns each].
template <int G>
__global__ void rhs_warp_kernel(const int n, const double* y, double* dy, const double* P,
                                const double* rho, const double* cp, const MechanismView m,
                                const ThermoView th, const ws::WarpTables tb, double* q,
                                const Radiation rad) {
  extern __shared__ double smem[];
  const Group<G> gr = Group<G>::here();
  const int ns = m.ns;
  const std::size_t nv = ns + 1;
  double* c = smem + (std::size_t)gr.in_block * 2 * ns;
  double* g = c + ns;
  double* qg = q + gr.index * ((std::size_t)m.nr + tb.nch + 1);
  for (std::size_t s = gr.index; s < (std::size_t)n; s += gr.count)
    ws::warp_reactor_rhs(y + s * nv, dy + s * nv, P[s], rho[s], cp[s], m, th, tb, c, g, qg, gr.ln,
                         rad);
}

// Shared per group: c, g, h [ns each]. J state-major, nnz(J) per state.
template <int G>
__global__ void jacobian_warp_kernel(const int n, const double* y, const double* P,
                                     const double* rho, const double* cp, const MechanismView m,
                                     const ThermoView th, const ws::WarpTables tb, const int* ptr,
                                     const int* idx, double* J, double* q) {
  extern __shared__ double smem[];
  const Group<G> gr = Group<G>::here();
  const int ns = m.ns;
  const std::size_t nv = ns + 1, nnz = ptr[ns + 1];
  double* c = smem + (std::size_t)gr.in_block * 3 * ns;
  double* g = c + ns;
  double* h = g + ns;
  double* qg = q + gr.index * ((std::size_t)m.nr + tb.nch + 1);
  for (std::size_t s = gr.index; s < (std::size_t)n; s += gr.count)
    ws::warp_reactor_jacobian(y + s * nv, P[s], rho[s], cp[s], m, th, tb, ptr, idx, J + s * nnz,
                              c, g, h, qg, gr.ln);
}

// Shared per group: row, pinv [ns+1 each]; pinv is copied out for the solves.
// FromJ false: M holds I - gamma J in the pattern of J (gamma unused); true: M
// holds J and the kernel assembles I - gamma J itself (lu_setup).
template <int G, bool FromJ>
__global__ void lu_factor_warp_kernel(const int n, const LuScheduleView lu, const double gamma,
                                      const double* M, double* a, double* pinv, int* pivot_ok) {
  extern __shared__ double smem[];
  const Group<G> gr = Group<G>::here();
  const std::size_t nv = lu.n;
  double* row = smem + (std::size_t)gr.in_block * 2 * nv;
  double* pv = row + nv;
  for (std::size_t s = gr.index; s < (std::size_t)n; s += gr.count) {
    double* as = a + s * lu.nnz_lu;
    if (FromJ)
      ws::warp_assemble_lu(lu, gamma, M + s * lu.nnz_a, as, gr.ln);
    else
      ws::warp_scatter_lu(lu, M + s * lu.nnz_a, as, gr.ln);
    const bool ok = ws::warp_factor_rows(lu, as, pv, row, gr.ln);
    for (int i = gr.ln.lane; i < lu.n; i += G)
      pinv[s * nv + i] = pv[i];
    if (gr.ln.lane == 0 && pivot_ok != nullptr)
      pivot_ok[s] = ok ? 1 : 0;
    gr.ln.sync();  // pv is read before the next state overwrites it
  }
}

// Shared per group: z [ns+1].
template <int G>
__global__ void lu_solve_warp_kernel(const int n, const LuScheduleView lu, const ws::WarpTables tb,
                                     const double* a, const double* pinv, const double* b,
                                     double* x) {
  extern __shared__ double smem[];
  const Group<G> gr = Group<G>::here();
  const std::size_t nv = lu.n;
  double* z = smem + (std::size_t)gr.in_block * nv;
  for (std::size_t s = gr.index; s < (std::size_t)n; s += gr.count)
    ws::warp_solve_lu(lu, tb, a + s * lu.nnz_lu, pinv + s * nv, b + s * nv, x + s * nv, z, gr.ln);
}

// Groups per block, blocks the GPU holds at once and shared memory per block
// for a kernel with per_group bytes of shared memory per group, from the
// device's limits.
template <class Kernel>
WarpBatch::Launch launch_for(Kernel kernel, const int G, const std::size_t per_group,
                             const char* what) {
  int dev, warp, sms, max_shared;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev));
  if (warp != ws::kWarp)
    throw std::invalid_argument("WarpBatch: needs a warp of 32 threads");
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  const int per_warp = ws::kWarp / G;
  const int warps =
      (int)std::min<std::size_t>(kWarpsPerBlock, (std::size_t)max_shared / (per_group * per_warp));
  if (warps < 1)
    throw std::invalid_argument(std::string("WarpBatch: too many species for ") + std::to_string(G)
                                + " lanes per state (" + what + ", shared memory)");
  WarpBatch::Launch l;
  l.groups_per_block = warps * per_warp;
  l.shared_bytes = per_group * l.groups_per_block;
  int per_sm;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, warps * ws::kWarp,
                                                           l.shared_bytes));
  if (per_sm < 1)
    throw std::runtime_error(std::string("WarpBatch: the ") + what + " kernel does not fit on an SM");
  l.max_blocks = per_sm * sms;
  return l;
}

template <int G>
void launches(const int ns, WarpBatch::Launch& rhs, WarpBatch::Launch& jac,
              WarpBatch::Launch& fac, WarpBatch::Launch& facj, WarpBatch::Launch& sol) {
  const std::size_t d = sizeof(double), nv = ns + 1;
  rhs = launch_for(rhs_warp_kernel<G>, G, 2 * ns * d, "RHS");
  jac = launch_for(jacobian_warp_kernel<G>, G, 3 * ns * d, "Jacobian");
  fac = launch_for(lu_factor_warp_kernel<G, false>, G, 2 * nv * d, "LU factor");
  facj = launch_for(lu_factor_warp_kernel<G, true>, G, 2 * nv * d, "LU setup");
  sol = launch_for(lu_solve_warp_kernel<G>, G, nv * d, "LU solve");
}

// Blocks for n states: enough for one group per state, at most what the GPU holds.
int blocks_for(const WarpBatch::Launch& l, const int n) {
  return std::min(l.max_blocks, (n + l.groups_per_block - 1) / l.groups_per_block);
}

}  // namespace

WarpBatch::WarpBatch(const MechanismView& m, const ThermoView& th, const SparsePattern& pattern,
                     const LuScheduleView& lu, const int lanes)
    : m_(m), th_(th), lu_(lu), tables_(m, pattern, lu), lanes_(lanes), nnz_j_(pattern.nnz()) {
  if (lanes == 8)
    launches<8>(m.ns, rhs_l_, jac_l_, fac_l_, facj_l_, sol_l_);
  else if (lanes == 16)
    launches<16>(m.ns, rhs_l_, jac_l_, fac_l_, facj_l_, sol_l_);
  else if (lanes == 32)
    launches<32>(m.ns, rhs_l_, jac_l_, fac_l_, facj_l_, sol_l_);
  else
    throw std::invalid_argument("WarpBatch: lanes must be 8, 16 or 32");

  CUDA_CHECK(cudaMalloc(&ptr_d_, sizeof(int) * pattern.ptr.size()));
  CUDA_CHECK(cudaMemcpy(ptr_d_, pattern.ptr.data(), sizeof(int) * pattern.ptr.size(),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&idx_d_, sizeof(int) * std::max<std::size_t>(pattern.idx.size(), 1)));
  CUDA_CHECK(cudaMemcpy(idx_d_, pattern.idx.data(), sizeof(int) * pattern.idx.size(),
                        cudaMemcpyHostToDevice));
  const std::size_t groups =
      std::max((std::size_t)rhs_l_.max_blocks * rhs_l_.groups_per_block,
               (std::size_t)jac_l_.max_blocks * jac_l_.groups_per_block);
  const std::size_t nq = (std::size_t)m.nr + tables_.view().nch + 1;
  CUDA_CHECK(cudaMalloc(&q_d_, sizeof(double) * nq * groups));
}

WarpBatch::~WarpBatch() {
  cuda_free_noexit(ptr_d_);
  cuda_free_noexit(idx_d_);
  cuda_free_noexit(q_d_);
}

void WarpBatch::rhs(double /*t*/, int n, const double* y, double* dy, const double* P,
                    const double* rho, const double* cp, const Radiation& rad,
                    cudaStream_t stream) const {
  if (n <= 0)
    return;
  const Launch& l = rhs_l_;
  const int blocks = blocks_for(l, n), threads = l.groups_per_block * lanes_;
  const ws::WarpTables tb = tables_.view();
  if (lanes_ == 8)
    rhs_warp_kernel<8><<<blocks, threads, l.shared_bytes, stream>>>(n, y, dy, P, rho, cp, m_, th_,
                                                                    tb, q_d_, rad);
  else if (lanes_ == 16)
    rhs_warp_kernel<16><<<blocks, threads, l.shared_bytes, stream>>>(n, y, dy, P, rho, cp, m_, th_,
                                                                     tb, q_d_, rad);
  else
    rhs_warp_kernel<32><<<blocks, threads, l.shared_bytes, stream>>>(n, y, dy, P, rho, cp, m_, th_,
                                                                     tb, q_d_, rad);
  CUDA_CHECK(cudaGetLastError());
}

void WarpBatch::jacobian(int n, const double* y, const double* P, const double* rho,
                         const double* cp, double* J, const Radiation& /*rad*/,
                         cudaStream_t stream) const {
  if (n <= 0)
    return;
  const Launch& l = jac_l_;
  const int blocks = blocks_for(l, n), threads = l.groups_per_block * lanes_;
  const ws::WarpTables tb = tables_.view();
  if (lanes_ == 8)
    jacobian_warp_kernel<8><<<blocks, threads, l.shared_bytes, stream>>>(
        n, y, P, rho, cp, m_, th_, tb, ptr_d_, idx_d_, J, q_d_);
  else if (lanes_ == 16)
    jacobian_warp_kernel<16><<<blocks, threads, l.shared_bytes, stream>>>(
        n, y, P, rho, cp, m_, th_, tb, ptr_d_, idx_d_, J, q_d_);
  else
    jacobian_warp_kernel<32><<<blocks, threads, l.shared_bytes, stream>>>(
        n, y, P, rho, cp, m_, th_, tb, ptr_d_, idx_d_, J, q_d_);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

template <bool FromJ>
void factor_launch(const WarpBatch::Launch& l, const int lanes, const int n,
                   const LuScheduleView& lu, const double gamma, const double* M, double* a,
                   double* pinv, int* pivot_ok, cudaStream_t stream) {
  const int blocks = blocks_for(l, n), threads = l.groups_per_block * lanes;
  if (lanes == 8)
    lu_factor_warp_kernel<8, FromJ>
        <<<blocks, threads, l.shared_bytes, stream>>>(n, lu, gamma, M, a, pinv, pivot_ok);
  else if (lanes == 16)
    lu_factor_warp_kernel<16, FromJ>
        <<<blocks, threads, l.shared_bytes, stream>>>(n, lu, gamma, M, a, pinv, pivot_ok);
  else
    lu_factor_warp_kernel<32, FromJ>
        <<<blocks, threads, l.shared_bytes, stream>>>(n, lu, gamma, M, a, pinv, pivot_ok);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void WarpBatch::lu_factor(int n, const double* M, double* a, double* pinv, int* pivot_ok,
                          cudaStream_t stream) const {
  if (n <= 0)
    return;
  factor_launch<false>(fac_l_, lanes_, n, lu_, 0., M, a, pinv, pivot_ok, stream);
}

void WarpBatch::lu_setup(int n, double gamma, const double* J, double* a, double* pinv,
                         int* pivot_ok, cudaStream_t stream) const {
  if (n <= 0)
    return;
  factor_launch<true>(facj_l_, lanes_, n, lu_, gamma, J, a, pinv, pivot_ok, stream);
}

void WarpBatch::lu_solve(int n, const double* a, const double* pinv, const double* b, double* x,
                         cudaStream_t stream) const {
  if (n <= 0)
    return;
  const Launch& l = sol_l_;
  const int blocks = blocks_for(l, n), threads = l.groups_per_block * lanes_;
  const ws::WarpTables tb = tables_.view();
  if (lanes_ == 8)
    lu_solve_warp_kernel<8><<<blocks, threads, l.shared_bytes, stream>>>(n, lu_, tb, a, pinv, b, x);
  else if (lanes_ == 16)
    lu_solve_warp_kernel<16><<<blocks, threads, l.shared_bytes, stream>>>(n, lu_, tb, a, pinv, b,
                                                                          x);
  else
    lu_solve_warp_kernel<32><<<blocks, threads, l.shared_bytes, stream>>>(n, lu_, tb, a, pinv, b,
                                                                          x);
  CUDA_CHECK(cudaGetLastError());
}
