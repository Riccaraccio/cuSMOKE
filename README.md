# cuSMOKE

GPU batch chemistry for the OpenSMOKE++ suite. Given many states `(T, P, Y[Ns])`,
cuSMOKE computes species formation rates and heat release on the GPU (Phase 1).
It then integrates many stiff batch reactors over a time step with SUNDIALS
CVODE (Phase 3). Results are validated against OpenSMOKE++ and benchmarked
against the CPU OpenMP sweep.

Consumers, in planned order:
- the premixed laminar flame 1D, with GPU chemistry in its RHS (Phase 2) and later its Jacobian;
- a GPU batch reactor (`cuSMOKE_BatchReactor`, Phase 3);
- the chemistry step of the OpenSMOKE cases in Basilisk, through a C API (Phase 4).

The roadmap is `~/CUDA_SUMMER_PROJECT_PLAN.md`.

Status: Phase 1, milestone M1.1 (data contract and layout).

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

Check the `cuSMOKE: nvcc ...` line in the configure output to confirm the
toolkit that was picked up. The default architecture is `75` (Turing). For other
GPUs, pass a list, for example
`-DCMAKE_CUDA_ARCHITECTURES="75;80-real;86-real;89-real;90"`.

## Layout

```
include/cusmoke/   public headers
src/               library sources (.cu / .cpp)
tests/             CTest executables
docs/              design notes (layout.md: data layout and kernel conventions)
```
