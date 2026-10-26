# SUNDIALS with CUDA (M3.0)

Phase 3 integrates batches of reactors with CVODE (SUNDIALS) on the GPU:
`NVECTOR_CUDA` holds the state, `SUNLinSol_SPGMR` gives the matrix-free solve
(M3.3), and `SUNMatrix_cuSparse` + `SUNLinSol_cuSolverSp_batchQR` give the
block-diagonal direct solve (M3.4–M3.5). cuSMOKE finds it with
`-DCUSMOKE_USE_SUNDIALS=ON`.

## Build choices, and why

| Option | Value | Why |
|---|---|---|
| Version | 7.9.0 (2026-09-03) | Latest release when M3.0 was done |
| `SUNDIALS_ENABLE_CUDA` | `ON` | `NVECTOR_CUDA`, `SUNMATRIX_CUSPARSE`, `SUNLINSOL_CUSOLVERSP` |
| `SUNDIALS_INDEX_SIZE` | `32` | `SUNMATRIX_CUSPARSE` and `SUNLINSOL_CUSOLVERSP` are built only with 32-bit indices. Caps vector length and matrix nonzeros at 2^31 ≈ 2.1e9 (see below) |
| `BUILD_SHARED_LIBS` / `BUILD_STATIC_LIBS` | `OFF` / `ON` | cuSMOKE links the CUDA runtime statically. Static SUNDIALS (also `CMAKE_CUDA_RUNTIME_LIBRARY=Static`) keeps one runtime per executable, with no `libcudart.so` next to a static copy |
| `CMAKE_POSITION_INDEPENDENT_CODE` | `ON` | Allows linking into a shared library later (the Phase 4 C API for Basilisk) |
| Packages | CVODE only | ARKODE, CVODES, IDA(S), KINSOL off. Rebuild if a later phase needs one |
| `CMAKE_CUDA_ARCHITECTURES` | `75` laptop, `80` A30 | Same rule as cuSMOKE: build for the GPU that runs it, or list both |

The 2^31 limit: the block-diagonal Jacobian of a batch has `n × nnz_per_state`
nonzeros. At 621 species that could pass 2^31 for large batches. M3.7 has to
check this. The plan already expects sparse or matrix-free solvers at that size.

## Laptop (done 2026-10-26)

Installed in `~/opt/sundials-7.9.0-cuda`. Recipe (any download folder works;
the source is the release tarball from GitHub):

```bash
curl -LO https://github.com/llnl/sundials/releases/download/v7.9.0/sundials-7.9.0.tar.gz
tar xzf sundials-7.9.0.tar.gz
cmake -S sundials-7.9.0 -B sundials-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/opt/sundials-7.9.0-cuda \
  -DSUNDIALS_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_RUNTIME_LIBRARY=Static \
  -DSUNDIALS_INDEX_SIZE=32 \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DSUNDIALS_ENABLE_ARKODE=OFF -DSUNDIALS_ENABLE_CVODES=OFF -DSUNDIALS_ENABLE_IDA=OFF \
  -DSUNDIALS_ENABLE_IDAS=OFF -DSUNDIALS_ENABLE_KINSOL=OFF \
  -DSUNDIALS_ENABLE_C_EXAMPLES=ON -DSUNDIALS_ENABLE_CUDA_EXAMPLES=ON \
  -DSUNDIALS_ENABLE_CXX_EXAMPLES=OFF -DSUNDIALS_ENABLE_FORTRAN_EXAMPLES=OFF
cmake --build sundials-build -j
cmake --install sundials-build
```

Check the configure output for `Added NVECTOR_CUDA module`,
`Added SUNMATRIX_CUSPARSE module` and `Added SUNLINSOL_CUSOLVERSP module`.
The build prints many "Work space functions ... deprecated" warnings from
SUNDIALS itself; they are harmless.

The three CVODE CUDA examples (`sundials-build/examples/cvode/cuda/`:
`cvRoberts_block_cusolversp_batchqr`, `cvAdvDiff_kry_cuda`,
`cvAdvDiff_kry_cuda_managed`) reproduce their reference `.out` files line for
line, step counts included.

Then cuSMOKE:

```bash
cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
      -DCUSMOKE_USE_SUNDIALS=ON -DSUNDIALS_ROOT=$HOME/opt/sundials-7.9.0-cuda
cmake --build build -j
ctest --test-dir build -R sundials --output-on-failure
```

## A30 (to do)

The same recipe, with the cluster fixes from `bench/README.md`
(`set-gcc-13.2`, CMake >= 3.24 from conda or pip, `unset NVCC_PREPEND_FLAGS`),
the cluster's `nvcc`, and `-DCMAKE_CUDA_ARCHITECTURES=80`. Build on a GPU node,
or anywhere `nvcc` is available, since compiling does not need a GPU. Run the
three examples and `test_sundials` on the A30 node.

## test_sundials

`tests/test_sundials.cu` integrates `n` independent linear chains A → B → C
(stiffness from 10 to 1e5 across the batch) and checks the end state against
the exact solution, once matrix-free (SPGMR) and once with cuSolverSp batched
QR. It tests the toolchain, not cuSMOKE. `ctest` runs it with 8 states; run
`build/test_sundials [n]` by hand for other sizes (default 1000).

Laptop, 2026-10-26, rtol 1e-8, atol 1e-14, to t = 1 s:

| states | SPGMR steps | SPGMR linear iterations | batch QR steps | wall time (both) |
|---|---|---|---|---|
| 2 | 296 | 413 | 295 | 1.8 s |
| 8 | 603 | 2008 | 504 | 5.5 s |
| 32 | 1480 | 8707 | 502 | 17 s |
| 1000 | 3569 | 20421 | 496 | 40 s |

What this shows for M3.3–M3.6:
- **Unpreconditioned GMRES degrades with the batch.** CVODE sees the batch as
  one system, so one Krylov space must resolve every state's eigenvalues at
  once. Linear failures shrink the shared step. The direct block solve doesn't
  depend on that and stays near 500 steps. CVODE's default limit of 500 steps
  per call was too low for SPGMR here (`CVodeSetMaxNumSteps`).
- **The step count grows with the batch even for the direct solve** (295 →
  ~500), because every state shares one step size and the error norm covers all
  of them. That is the M3.6 question, on a toy problem.
- **The cost per iteration is fixed overhead.** About 1.4 ms per GMRES iteration
  whatever the batch size: each iteration is a chain of small kernels and
  reductions that synchronize with the host. On WSL2 that dominates. For small
  batches the GPU integrator will be limited by launches and syncs, not by the
  RHS.
- SPGMR counts can differ by a few between runs: GPU reductions don't always
  add in the same order.
