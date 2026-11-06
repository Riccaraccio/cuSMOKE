#include "LUFactor.cuh"
#include "LUFactorDevice.cuh"
#include "LaunchConfig.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <stdexcept>

// 1. Kernels: one thread = one state. The schedule is shared, so every lane
// of a warp reads the same index at the same time; the values are per state.

__global__ void lu_setup_kernel(int n, LuScheduleView lu, double gamma, const double* J,
                                std::size_t j_state, std::size_t j_entry, double* a,
                                std::size_t a_state, std::size_t a_entry, int* pivot_ok) {
  const std::size_t s = blockIdx.x * blockDim.x + threadIdx.x;

  if (s >= n)
    return;

  double* as = a + s * a_state;
  assemble_lu(lu, gamma, J + s * j_state, j_entry, as, a_entry);
  const bool ok = factor_lu(lu, as, a_entry);
  if (pivot_ok != nullptr)
    pivot_ok[s] = ok ? 1 : 0;
}

__global__ void lu_factor_kernel(int n, LuScheduleView lu, const double* M, std::size_t m_state,
                                 std::size_t m_entry, double* a, std::size_t a_state,
                                 std::size_t a_entry, int* pivot_ok) {
  const std::size_t s = blockIdx.x * blockDim.x + threadIdx.x;

  if (s >= n)
    return;

  double* as = a + s * a_state;
  scatter_lu(lu, M + s * m_state, m_entry, as, a_entry);
  const bool ok = factor_lu(lu, as, a_entry);
  if (pivot_ok != nullptr)
    pivot_ok[s] = ok ? 1 : 0;
}

// The permuted vector of solve_lu in a per-thread array (local memory, 8 * MaxN
// bytes per thread), sized at compile time like the RHS's arrays (Reactor.cu).
template <int MaxN>
__global__ void lu_solve_kernel(int n, LuScheduleView lu, const double* a, std::size_t a_state,
                                std::size_t a_entry, const double* b, double* x) {
  const std::size_t s = blockIdx.x * blockDim.x + threadIdx.x;

  if (s >= n)
    return;

  double z[MaxN];
  const std::size_t y0 = s * lu.n;
  solve_lu(lu, a + s * a_state, a_entry, b + y0, x + y0, 1, z, 1);
}

// 2. Launchers.

void batch_lu_setup(int n, const LuScheduleView& lu, double gamma, const double* J,
                    std::size_t j_state, std::size_t j_entry, double* a, std::size_t a_state,
                    std::size_t a_entry, int* pivot_ok, cudaStream_t stream) {
  if (n == 0)
    return;

  const int block = block_size_for(lu_setup_kernel, n);
  const int grid = (n + block - 1) / block;
  lu_setup_kernel<<<grid, block, 0, stream>>>(n, lu, gamma, J, j_state, j_entry, a, a_state,
                                              a_entry, pivot_ok);
  CUDA_CHECK(cudaGetLastError());
}

void batch_lu_factor(int n, const LuScheduleView& lu, const double* M, std::size_t m_state,
                     std::size_t m_entry, double* a, std::size_t a_state, std::size_t a_entry,
                     int* pivot_ok, cudaStream_t stream) {
  if (n == 0)
    return;

  const int block = block_size_for(lu_factor_kernel, n);
  const int grid = (n + block - 1) / block;
  lu_factor_kernel<<<grid, block, 0, stream>>>(n, lu, M, m_state, m_entry, a, a_state, a_entry,
                                               pivot_ok);
  CUDA_CHECK(cudaGetLastError());
}

template <int MaxN>
void launch_solve(int n, const LuScheduleView& lu, const double* a, std::size_t a_state,
                  std::size_t a_entry, const double* b, double* x, cudaStream_t stream) {
  const int block = block_size_for(lu_solve_kernel<MaxN>, n);
  const int grid = (n + block - 1) / block;
  lu_solve_kernel<MaxN><<<grid, block, 0, stream>>>(n, lu, a, a_state, a_entry, b, x);
  CUDA_CHECK(cudaGetLastError());
}

// n = ns + 1: the sizes of the other kernels' MaxNs, plus T.
void batch_lu_solve(int n, const LuScheduleView& lu, const double* a, std::size_t a_state,
                    std::size_t a_entry, const double* b, double* x, cudaStream_t stream) {
  if (n == 0)
    return;

  if (lu.n <= 33)
    launch_solve<33>(n, lu, a, a_state, a_entry, b, x, stream);
  else if (lu.n <= 65)
    launch_solve<65>(n, lu, a, a_state, a_entry, b, x, stream);
  else if (lu.n <= 129)
    launch_solve<129>(n, lu, a, a_state, a_entry, b, x, stream);
  else if (lu.n <= 257)
    launch_solve<257>(n, lu, a, a_state, a_entry, b, x, stream);
  else if (lu.n <= 641)
    launch_solve<641>(n, lu, a, a_state, a_entry, b, x, stream);
  else
    throw std::invalid_argument("too many species");
}
