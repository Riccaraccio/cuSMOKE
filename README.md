<h1 align="center">
  <img src="assets/banner.svg" alt="cuSMOKE: GPU-accelerated chemical kinetics, inspired by the OpenSMOKE library, built for CUDA" width="100%">
</h1>

GPU batch chemistry for the OpenSMOKE++ suite. Given many states `(T, P, Y[Ns])`,
cuSMOKE computes species formation rates and heat release on the GPU (Phase 1).
It then integrates many stiff batch reactors over a time step (Phase 3): with
one SUNDIALS CVODE over the batch, and with a Rosenbrock-W integrator per
state. Results are validated against OpenSMOKE++ and benchmarked against the
CPU OpenMP sweep.

Consumers, in planned order:
- the premixed laminar flame 1D, with GPU chemistry in its RHS (Phase 2) and later its Jacobian;
- a GPU batch reactor (`cuSMOKE_BatchReactor`, Phase 3);
- the chemistry step of the OpenSMOKE cases in Basilisk, through a C API (Phase 4).

The roadmap is `~/CUDA_SUMMER_PROJECT_PLAN.md`.

Status (2026-11-13): Phase 3, milestone M3.6.

- Phase 1 (M1.1-M1.7) is done: formation rates and heat release, validated on
  five mechanisms (H2/CO, GRI-Mech 3.0, CRECK 114, 368 and 621 species).
- Phase 3, M3.0-M3.5 are done: the batch-reactor RHS, the CPU reference
  datasets, one CVODE over the batch (option A), the analytic Jacobian and the
  fixed-pattern sparse LU. Option A is behind CPU CVODE on most batches with
  chemistry, because the whole batch takes the steps of its stiffest state
  (`bench/README.md`).
- M3.6, the per-state Rosenbrock-W integrator (option C): the CPU method is
  written and tested (`docs/rosenbrock.md`), and the thread-per-state GPU
  kernel (`src/RoswBatch.cu`) matches it step for step on the H2/CO and GRI
  batches. Next: states that finish early, then the comparison of options.
- Phases 2 (flame) and 4 (Basilisk) have not started.
- Phase 4, M4.3 (2026-11-27): the C API, `libcusmoke_c.so` with
  `include/cusmoke/cusmoke.h`, integrates a batch of cells with option C on
  persistent GPU buffers (`docs/capi.md`).

## Build

Requires CMake ≥ 3.24 and a CUDA toolkit (developed with 12.6). The OpenSMOKE++
adapter and the tests that use OpenSMOKE++ as reference also need OpenSMOKE++ (set
`OpenSMOKEpp_ROOT` to the checkout that contains `source/`), Eigen3 and Boost
(filesystem, regex); configure with `-DCUSMOKE_WITH_OPENSMOKE=OFF` to build without them.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Phase 3 also needs SUNDIALS built with CUDA (`docs/sundials.md`): add
`-DCUSMOKE_USE_SUNDIALS=ON -DSUNDIALS_ROOT=<prefix>`.

Check the `cuSMOKE: nvcc ...` line in the configure output to confirm the
toolkit that was picked up. The default architecture is `75` (Turing). For other
GPUs, pass a list, for example
`-DCMAKE_CUDA_ARCHITECTURES="75;80-real;86-real;89-real;90"`.

## Layout

```
include/cusmoke/   public headers: cusmoke.h, the C API (docs/capi.md)
src/               library sources (.cu / .cpp) and internal headers
tests/             CTest executables, CPU references, test mechanisms
bench/             benchmarks against the CPU, results and plots (README.md)
docs/              design notes (layout.md: data layout and kernel conventions)
assets/            logo and banner (SVG; banner.png is the GitHub social preview)
```
