# The C API (M4.3, 2026-11-27)

`libcusmoke_c.so` integrates a batch of gas cells over one chemistry step on
the GPU, with option C (`rosw_batch`, warp-per-state, Jacobian age 20; the
M3.7 decision, `docs/integrator-choice.md`), from plain C. It is the entry
point of Phase 4: the sandbox's `chemistry.h` will gather its active gas
cells, make one call, and scatter the results back (M4.4).

- Header: `include/cusmoke/cusmoke.h` (C99, CUDA-free, the reference for every
  function).
- Source: `src/capi/cusmoke_capi.cpp`, plus the persistent workspace of
  `rosw_batch_device` (`src/RoswBatch.h`).
- Tests: `tests/test_capi.c` (ctest `capi_<mech>`) and
  `tests/test_capi_dataset.cpp` (ctest `capi_<batch>_<mech>`).

## Use

```c
#include "cusmoke/cusmoke.h"

cusmoke_options opt = cusmoke_default_options();
opt.rtol = 1.19e-5;              /* the sandbox's tolerances */
opt.atol_Y = 1e-10;
opt.atol_T = 1e-10;
cusmoke_t h;
if (cusmoke_init (kinfolder, &opt, &h) != CUSMOKE_SUCCESS)
  fprintf (stderr, "%s\n", cusmoke_last_error ());
assert (cusmoke_num_species (h) == NGS);   /* and the names, in order */

/* each chemistry step: gather n cells into y[n*(NGS+1)] (Y, then T) and P[n] */
cusmoke_integrate (h, n, dtc, y, P, rho, cp, sources, status, &stats);
/* scatter y (and sources) back; a cell with status != 0 failed */

cusmoke_free (h);
```

From Basilisk, as for the OpenSMOKE++ interface (`src/opensmoke.h`):

```c
#pragma autolink -L$CUSMOKE_ROOT/build -lcusmoke_c
```

Add `-I$(CUSMOKE_ROOT)/include` to `CFLAGS` in the Makefile, and put
`$CUSMOKE_ROOT/build` on `LD_LIBRARY_PATH`, as `set-basilisk` does for
`libopensmoke.so`. The program needs no CUDA flags. The library carries its
own static CUDA runtime and needs only the driver.

## What a call does

1. It checks every cell (finite `T > 0`, `P > 0`, finite `Y`, some positive
   `Y_k`, positive `rho` and `cp` if given). On the first bad cell it returns
   `CUSMOKE_ERROR_INVALID_ARGUMENT`, names the cell, and leaves `y` unchanged.
2. It packs `y` and `P, rho, cp` into pinned host buffers, then copies them to
   device buffers.
3. It runs `rosw_batch_device`, the kernels of `rosw_batch` on those device
   arrays, with a `RoswWorkspace` kept in the handle.
4. If `sources` is given, it evaluates `batch_rhs` at the end states and
   multiplies by `rho` (species) and `rho cp` (T). That gives `MW_k wdot_k`
   and `Q`, what the sandbox's reactor writes to `data.sources`.
5. It copies the states back and fills `status` and `stats`.

Every buffer (device, pinned, and the workspace's per-state `J`, LU factors,
stages, `WarpStateTables` and pattern) is allocated on the first call large
enough to need it. It grows by at least 25% when a batch outgrows it, and is
kept until `cusmoke_free`. A run whose batch size drifts with the adaptive
grid therefore stops allocating after a few steps. `cusmoke_reserve(h, n)`
allocates up front. Before this change `rosw_batch` allocated, uploaded and
freed all of it on every call, and rebuilt the warp tables each time. It
still does when called directly: it builds a workspace for the call.

### The physics, and what differs from the sandbox

The reactor is `batch_rhs`'s: constant pressure, `T` clamped to
[200, 5000] K, `Y_k <= 1`, no lower bound (signed concentrations), and `rho`
and `cp` frozen over `dt`. You choose where `rho` and `cp` come from:

- **Pass them** (`rho`, `cp` non-NULL). This is the sandbox without `VARPROP`,
  where the reactor uses the case's constants `rhoG`, `cpG`.
- **Pass NULL**: each cell's own values at the start of the step
  (`cusmoke_mixture_properties`: ideal gas, NASA-7, `Y` clipped at 0 and
  normalized, as `make_reference` does). They match OpenSMOKE++'s to 6e-16
  (H2/CO) and 8e-16 (GRI) on the reference batches.

With `VARPROP` the sandbox recomputes `rho` and `cp` from the current state
in every RHS evaluation. The option for it is
`cusmoke_options::variable_properties = 1` (2026-11-30; `rho` and `cp` of
`cusmoke_integrate` are then unused, and the sources are unchanged: `MW_k
wdot_k` and `Q` do not depend on them; `docs/layout.md`, "Variable rho and
cp"). Checked by `capi_variable_<batch>_<mech>` against the variable-property
reference batches. The default stays frozen, the sandbox without `VARPROP`.

The optically thin radiation of the sandbox (`radiation.h`,
`opensmoke_optically_thin`, on in every case built with OpenSMOKE++) is
`cusmoke_options::radiation_T_env` (2026-11-30): the case's `TG0` [K] turns it
on, 0 (the default) leaves it off. It enters `dT/dt` at every RHS evaluation
and the energy source (`sources[ns]` is `Q + divq_rad`, as the sandbox's
`sources[NGS] = dy[NGS] rhog cpg`); the Jacobian leaves it out
(`docs/rosenbrock.md`, "Radiation"). Checked by `capi_radiation_<batch>_<mech>`
and `capi_variable_radiation_burning_<mech>`.

Not yet supported:

- **DRG** (`GAS_DRG`): the full mechanism only.
- The frozen-cell gate stays in the caller. Gate first, then pass only the
  cells to solve.

### Failed cells

A cell's failure (singular matrix, non-finite value, step too small, too many
steps) is its `status`, not an error of the call. The cell then holds the
last state its integration accepted, somewhere inside the step. The
sandbox's CPU path keeps the state the step started from when the solve
diverges. To do the same, keep a copy of `y` before the call.

### Errors

`cusmoke_last_error()` returns the message of the last failed call on the
calling thread.

A CUDA error returns `CUSMOKE_ERROR_CUDA`, also inside the library's own
classes (`CUDA_CHECK` in `src/cuCommon.cuh` throws `CudaError`). Examples:
no device, out of device memory, a device that refuses one more process
(`cudaErrorDevicesUnavailable`: MPS admits at most 48 client processes per
GPU on the A30, so in a run of 64 ranks on one GPU, 16 of them fail in
`cusmoke_init`). After the error, free the handle: its device state is not
known, and an error raised during a kernel (an illegal address) leaves the
process's CUDA context unusable. Under MPI, stop every rank with
`MPI_Abort()`: a plain `exit()` on one rank leaves the others waiting in
their next collective.

One kind of error still ends the process instead of returning: a malformed
`kinetics.xml`, which OpenSMOKE++'s maps report with `exit()`. A missing file
is caught first and returns `CUSMOKE_ERROR_MECHANISM`.

### Threads, ranks and devices

A handle is not thread-safe. Use one per MPI rank, or one per thread. It
stays on the device that was current at `cusmoke_init`, or on
`options.device`, and every call restores the caller's current device. Several
ranks sharing one GPU (with or without MPS) is M4.5.

### Transport properties (API version 3)

`cusmoke_transport_properties` gives the conductivity, the mixture-averaged
diffusion coefficients and the thermal diffusion ratios of the light species
for n states, as OpenSMOKE++'s `TransportPropertiesMap_CHEMKIN`. It was written
for the premixed flame (Phase 2), and is also a candidate for M4.6.

- The fits are read at `cusmoke_init` from the `Transport` block of
  kinetics.xml. A mechanism without that block still loads; the call then
  returns `CUSMOKE_ERROR_MECHANISM`.
- Consecutive states with equal T and P share their binary diffusion
  coefficients. The results are the same bits either way.
- Design, checks and timings: `docs/flame-transport.md`, "GPU transport".

## Linking next to OpenSMOKE++

A Basilisk program already links `libopensmoke.so`, which contains its own
copy of OpenSMOKE++. OpenSMOKE++ defines non-inline functions in its headers
(`CLAUDE.md`), so two copies in one link would collide. The C API is
therefore a shared library that exports nothing but the API:

- `src/capi/cusmoke_capi.cpp` is the library's only translation unit that
  includes OpenSMOKE++. It is compiled with `-fvisibility=hidden`.
- `--exclude-libs,ALL` hides the static archives (`libcusmoke.a`, the CUDA
  runtime).
- A version script (`src/capi/cusmoke_c.map`) keeps `cusmoke_*` global and
  everything else local. `std::` and Boost template instantiations keep
  default visibility through their headers' pragmas, so the visibility flags
  alone left 131 dynamic symbols. With the script, `nm -D --defined-only`
  lists the 12 functions of the header and nothing else.

`libcusmoke.a` is built position-independent for this
(`POSITION_INDEPENDENT_CODE`). The library depends on
`libboost_filesystem`, `libstdc++` and the CUDA driver.

## Checks

GTX 1650 Ti Max-Q (sm_75), CUDA 12.6, Release, 2026-11-27.

**`capi_<mech>`** (`test_capi.c`): plain C99, compiled with `-Wpedantic
-Werror` so that the header is checked as C, and linked to `libcusmoke_c`
only. It checks:

- the error paths, and that a failed call leaves `y` unchanged;
- the species queries;
- `rho` against `P MW/(R T)` to 1e-12;
- four H2/air cells (300, 1000, 1200, 2000 K, 1 atm) over 1 ms. `sum Y`
  stays 1 within 2.4e-15, the species sources sum to 0 within 3.3e-16
  kg/(m³ s), the cold cell stays put, and the 1200 K cell ignites.

| Mechanism | 4 cells over 1 ms | `cusmoke_init` |
|---|---|---|
| H2/CO (21 species) | 0.87 s | 1.27 s (with CUDA context creation) |
| GRI 3.0 (53) | 0.90 s | 0.24 s |
| CRECK 114 | 3.1 s | 0.26 s |

The time of 4 cells is the latency of the slowest one, not throughput (the
speedup curve is `docs/speedup.md`). Copies take 0.5 to 0.7 ms per call, the
sources 3 to 13 ms.

**Bit for bit against `rosw_batch`.** `test_capi_dataset --warp 0 --same`,
against `test_rosw_batch --warp 0 --twin 0 --share-jacobian 1 --out`, both on
200 states (thread-per-state): H2/CO ignition 0 of 4,400 values differ, GRI
burning 0 of 10,800.

**`capi_<batch>_<mech>`** (`test_capi_dataset`, the reference batches at
`test_rosw_batch`'s limits): all eight pass, with the same largest errors as
`rosw_batch` (H2/CO ignition 670 tolerance units). With `rho = cp = NULL`,
GRI burning passes at 13.6 tolerance units against a limit of 300.

**The warp kernel is not bit-reproducible.** The warp kernel scatters `J`
with `atomicAdd` (`src/WarpStateDevice.cuh`, `docs/rosenbrock.md`). The
order of the additions depends on scheduling, and so does the rounding of
`J`. A cell's end state can therefore change at rounding level from one call
to the next, or with the batch around it. Two calls of the same 64 H2/CO
cells left 31 cells different in some bit. Against the batch of four, the
64 cells were off by 3.8e-7 tolerance units at most. One flipped
accept/reject decision could move a cell by up to its tolerance, so
`test_capi` allows 1 unit.

The thread kernel has no atomics. It is bit-identical across batches of 4
and 8, across calls, after `cusmoke_reserve`, and with `rho`/`cp` given or
NULL. It agrees with the warp kernel within 0.26 (H2/CO), 1.6 (GRI) and 0.38
(CRECK 114) tolerance units over 1 ms. 8 lanes against 32 differ by 3e-7
units.

Bit-reproducible runs (debugging, regression against the CPU) need
`warp_per_state = 0`, which is slow: 51 s for 4 CRECK 114 cells over 1 ms,
against 3.1 s.

## Next

- M4.3's third item: a minimal Basilisk test in the sandbox that links
  `libcusmoke_c` and integrates a few cells.
- M4.4: the gather and scatter in `chemistry-cell.h` behind `-DCUSMOKE`,
  including the species and temperature `sources` for the solid path.
