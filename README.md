<h1 align="center">
  <img src="assets/banner.svg" alt="cuSMOKE: GPU-accelerated chemical kinetics, inspired by the OpenSMOKE library, built for CUDA" width="100%">
</h1>

GPU batch chemistry for the OpenSMOKE++ suite. Given many states `(T, P, Y[Ns])`,
cuSMOKE computes species formation rates, heat release and transport properties
on the GPU, and integrates many stiff constant-pressure batch reactors over a
time step. Results are validated against OpenSMOKE++ (about 1e-10 relative on
the rates) and benchmarked against CPU CVODE with OpenMP.

## What it provides

- **Rates and heat release** for batches of states, thread-per-state, on
  mechanisms from H2/CO to CRECK 621 species (`src/Kinetics.cu`).
- **Batch-reactor integration**, two integrators:
  - option C, the production one: Rosenbrock-W ROS34PW2 per state,
    warp-per-state, with an analytic sparse Jacobian, a fixed-pattern sparse LU
    and adaptive Jacobian reuse (`src/RoswBatch.h`, `docs/rosenbrock.md`);
  - option A, baseline and fallback: one SUNDIALS CVODE over the whole batch
    with the same sparse LU (`src/CvodeBatch.h`, `docs/cvode_batch.md`).
  Optically thin radiation and variable `rho`/`cp` are supported by option C.
- **A C API** (`include/cusmoke/cusmoke.h`, `libcusmoke_c.so`, `docs/capi.md`)
  for CFD codes, used by the Basilisk chemistry step and by OpenSMOKE++'s
  premixed laminar flame 1D (`docs/premixed-flame.md`).
- **`cusmoke_batchreactor`**, ignition-delay maps on the GPU from an OpenSMOKE++
  BatchReactor input (`docs/batchreactor.md`).

Why option C, and how the GPU compares with the CPU: `docs/integrator-choice.md`
and `docs/speedup.md`.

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

Option A, the CPU reference datasets and their tests need SUNDIALS built with
CUDA (`docs/sundials.md`): add `-DCUSMOKE_USE_SUNDIALS=ON -DSUNDIALS_ROOT=<prefix>`.

Check the `cuSMOKE: nvcc ...` line in the configure output to confirm the
toolkit that was picked up. The default architecture is `75` (Turing). For other
GPUs, pass a list, for example
`-DCMAKE_CUDA_ARCHITECTURES="75;80-real;86-real;89-real;90"`.

## Layout

```
include/cusmoke/   public header: cusmoke.h, the C API (docs/capi.md)
src/               library sources (.cu / .cpp) and internal headers
apps/              cusmoke_batchreactor
tests/             CTest executables, CPU references, test mechanisms
bench/             benchmark scripts and plots (README.md)
docs/              design notes and results
assets/            logo and banner (SVG; banner.png is the GitHub social preview)
```

## Documentation

| Topic | Document |
|---|---|
| Memory layout of every device buffer | `docs/layout.md` |
| Jacobian, sparse LU | `docs/jacobian.md` |
| Option C (Rosenbrock-W) | `docs/rosenbrock.md` |
| Option A (CVODE over the batch) | `docs/cvode_batch.md`, `docs/sundials.md` |
| Choice of integrator | `docs/integrator-choice.md` |
| CPU reference datasets, analytic test | `docs/reference.md`, `docs/analytic.md` |
| Speedup against the CPU | `docs/speedup.md`, `docs/flames.md`, `docs/snapshot.md` |
| Profiling | `docs/profiling.md` |
| C API | `docs/capi.md` |
| Batch-reactor sweeps | `docs/batchreactor.md` |
| Premixed flame 1D | `docs/premixed-flame.md`, `docs/flame-transport.md` |
| Literature | `docs/literature.md` |
| Zero-RK comparison | `bench/zerork/README.md` |
