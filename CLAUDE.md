# cuSMOKE

Standalone CUDA library for batched chemistry: many states `(T, P, Y[Ns])` in,
species formation rates and heat release out (Phase 1), then batched stiff
integration of many batch reactors with SUNDIALS CVODE (Phase 3). Consumers, in
order: the premixed flame 1D (Phase 2), a GPU batch reactor (Phase 3), and the
Basilisk chemistry step through a C API (Phase 4). Validated against OpenSMOKE++ and benchmarked against
its CPU OpenMP sweep. Roadmap: `~/CUDA_SUMMER_PROJECT_PLAN.md`.

The user writes the CUDA kernels; this project is for learning. Plumbing (parsers,
CPU references, harnesses, scripts, the C API) may be written on request. Don't
write finished kernels for milestone deliverables; review and explain instead.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # add -DCMAKE_CUDA_COMPILER=... if nvcc is not on PATH
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Run `ctest` after every change. Each test executable returns non-zero on failure.

## Rules

- Call `enable_language(CUDA)` and set `CMAKE_CUDA_ARCHITECTURES` before any `add_library` or `add_executable`.
- Never add `--use_fast_math`, globally or per target. Validation requires ~1e-10 relative agreement with OpenSMOKE++.
- Public headers in `include/cusmoke/` stay CUDA-free (no `cuda_runtime.h`, no `cudaStream_t`). Only raw pointers and sizes cross the interface; device state hides behind an opaque handle.
- Keep device functions header-only (`.cuh` included by the `.cu` that defines the kernel). Leave `CUDA_SEPARABLE_COMPILATION` off.
- Check every CUDA API call, and call `cudaGetLastError()` after each launch.
- Code must run on GPUs other than `sm_75`. Don't hardcode architecture limits (shared memory, registers, threads per SM); query them at runtime.
- The memory layout is defined in `docs/layout.md`. Follow it, and update the doc when the layout changes.
- Never invent performance numbers. Report only measured ones, with the GPU and build type.
