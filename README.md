# cuSMOKE

GPU batch chemistry for the OpenSMOKE++ suite: given many states `(T, P, Y[Ns])`,
compute species formation rates and heat release on the GPU, validated against
OpenSMOKE++ and benchmarked against the CPU OpenMP sweep.

Status: Phase 1, milestone M1.1 (data contract and layout).

## Build

Requires CMake ≥ 3.24 and a CUDA toolkit (developed with 12.6).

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
docs/              design notes (layout.md: M1.1 data contract)
```
