#include "Jacobian.cuh"
#include "JacobianDevice.cuh"
#include "LaunchConfig.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <stdexcept>

// 1. Kernel: one thread = one state. Per-thread arrays: 4 * 8 * MaxNs bytes
// of local memory (c, g, h, wdot).
template <int MaxNs>
__global__ void batch_jacobian_kernel(int n, const double* y, const double* P, const double* rho,
                                      const double* cp, MechanismView m, ThermoView th,
                                      const int* ptr, const int* idx, double* J,
                                      std::size_t state_stride, std::size_t entry_stride)
{
  const std::size_t s = blockIdx.x*blockDim.x + threadIdx.x;

  if (s >= n) return;

  device_batch_reactor_jacobian<MaxNs>(y + (std::size_t)(m.ns+1)*s, 1, P[s], rho[s], cp[s],
                                       m, th, ptr, idx, J + s*state_stride, entry_stride);
}

// 2. Launcher for one MaxNs.
template <int MaxNs>
void launch_jacobian(int n, const double* y, const double* P, const double* rho,
                     const double* cp, const MechanismView& m, const ThermoView& th,
                     const int* ptr, const int* idx, double* J, std::size_t state_stride,
                     std::size_t entry_stride, cudaStream_t stream)
{
  const int block = block_size_for(batch_jacobian_kernel<MaxNs>, n);
  const int grid = (n + block - 1)/block;   // one thread per state
  batch_jacobian_kernel<MaxNs><<<grid, block, 0, stream>>>(n, y, P, rho, cp, m, th, ptr, idx, J,
                                                           state_stride, entry_stride);
  CUDA_CHECK(cudaGetLastError());
}

// 3. The function declared in Jacobian.cuh.
void batch_jacobian(int n, const double* y, const double* P, const double* rho,
                    const double* cp, const MechanismView& m, const ThermoView& th,
                    const int* ptr, const int* idx, double* J, std::size_t state_stride,
                    std::size_t entry_stride, cudaStream_t stream)
{
  if (n == 0)
    return;

  if      (m.ns <=   32) launch_jacobian<32> (n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=   64) launch_jacobian<64> (n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=  128) launch_jacobian<128>(n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=  256) launch_jacobian<256>(n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else if (m.ns <=  640) launch_jacobian<640>(n, y, P, rho, cp, m, th, ptr, idx, J, state_stride, entry_stride, stream);
  else throw std::invalid_argument("too many species");
}

// 4. entry_to_state_major: a tiled transpose of the nnz x n matrix src
// (row e = entry, column s = state) into the n x nnz matrix dst. A block of
// TILE x ROWS threads moves one TILE x TILE tile: it reads TILE entries of
// TILE consecutive states (lanes along s: coalesced), then writes TILE
// states of TILE consecutive entries (lanes along e: coalesced). The +1
// column keeps the column reads of the tile off a single shared-memory bank.
// TILE and ROWS are the tile's shape, not hardware limits: 8.4 KB of shared
// memory and 256 threads fit every GPU.
namespace {
constexpr int TILE = 32, ROWS = 8;
}

__global__ void entry_to_state_major_kernel(int n, std::size_t nnz,
                                            const double* __restrict__ src, std::size_t ld,
                                            double* __restrict__ dst)
{
  __shared__ double tile[TILE][TILE + 1];
  const std::size_t s0 = (std::size_t)blockIdx.x*TILE, e0 = (std::size_t)blockIdx.y*TILE;

  for (int r = threadIdx.y; r < TILE; r += ROWS) {
    const std::size_t e = e0 + r, s = s0 + threadIdx.x;
    if (e < nnz && s < (std::size_t)n)
      tile[r][threadIdx.x] = src[e*ld + s];
  }
  __syncthreads();
  for (int r = threadIdx.y; r < TILE; r += ROWS) {
    const std::size_t s = s0 + r, e = e0 + threadIdx.x;
    if (e < nnz && s < (std::size_t)n)
      dst[s*nnz + e] = tile[threadIdx.x][r];
  }
}

void entry_to_state_major(int n, std::size_t nnz, const double* src, std::size_t ld,
                          double* dst, cudaStream_t stream)
{
  if (n == 0 || nnz == 0)
    return;
  if (ld < (std::size_t)n)
    throw std::invalid_argument("entry_to_state_major: ld < n");

  int dev, max_grid_y;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_grid_y, cudaDevAttrMaxGridDimY, dev));
  const std::size_t tiles_e = (nnz + TILE - 1)/TILE;
  if (tiles_e > (std::size_t)max_grid_y)
    throw std::invalid_argument("entry_to_state_major: too many entries for one grid");

  const dim3 block(TILE, ROWS);
  const dim3 grid((n + TILE - 1)/TILE, (unsigned)tiles_e);
  entry_to_state_major_kernel<<<grid, block, 0, stream>>>(n, nnz, src, ld, dst);
  CUDA_CHECK(cudaGetLastError());
}
