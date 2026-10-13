# Batch state layout (M1.1)

Implemented in `src/BatchState.cuh` / `src/BatchState.cu`; checked by
`tests/test_roundtrip.cu`. Measurements: GTX 1650 Ti Max-Q (sm_75), CUDA 12.6,
`-O3`, `guide/examples/ch06_layout.cu` (memory-bound toy kernel, one read of
each state's `Y`).

## Layout

**SoA, `Y[k*ld + s]`** (species-major, states contiguous). SoA is never slower
and the AoS penalty grows with the mechanism, which is the case that matters:

| NS | states | AoS, thread-per-state | SoA, thread-per-state | SoA / AoS |
|---|---|---|---|---|
| 10 | 2²⁰ | 145 GB/s | 144 GB/s | 1.0× |
| 53 (GRI-Mech 3.0) | 2²⁰ | 79 GB/s | 150 GB/s | 1.9× |
| 621 (CRECK soot) | 2¹⁶ | 31 GB/s | 155 GB/s | 5.1× |

At 10 species an AoS row is only 80 bytes, so a warp's rows still share cache
lines; the gap opens once a row spans many lines.

## Leading dimension

`ld = ((n + 31) / 32) * 32`. A multiple of 32 makes a warp's 32 states read
one aligned run per species row, and every row starts 256-byte aligned
(32 doubles), like the `cudaMalloc` base.

## Thread mapping assumed

**Thread-per-state.** With SoA, lane `s` of a warp reads `Y[k*ld + s]`, so
each species access is coalesced. Warp-per-state over SoA is the slow
combination (45 GB/s at NS = 621, 10 GB/s at NS = 10), and a toy kinetics loop
on the real CRECK connectivity favoured thread-per-state at large batches
(guide ch. 9).

## Buffer contents and offsets

One `cudaMalloc` of `ld * (3 + 2*ns)` doubles, as rows of `ld`:

| Array | Offset (doubles) | Rows | |
|---|---|---|---|
| `T` [K] | `0` | 1 | input |
| `P` [Pa] | `ld` | 1 | input |
| `Y` | `2*ld` | `ns` | input |
| `wdot` | `(2+ns)*ld` | `ns` | output |
| `Q` | `(2+2*ns)*ld` | 1 | output |

Inputs and outputs are each contiguous, so `upload` and `download` are one
`cudaMemcpy` each. All offsets and indices are computed in `size_t`: at
NS = 621 a state takes 1245 doubles (about 10 KB), and `int` products overflow
within the batch sizes the A30 can hold.

## Padding states

States `n..ld-1` hold a benign valid state: `T = 1000 K`, `P = 101325 Pa`,
`Y_k = 1/ns`. They are written once in the constructor and never overwritten.
Zeros are not safe: `T = 0` gives `log(0)` and `1/0`, and the resulting
inf/NaN would leak into any reduction over states. Kernels may compute padding
states; `download` discards them.

## Host interface

The caller passes **AoS** (`Y_aos[s*ns + k]`, the natural per-state CPU
layout); the device holds SoA. Packing happens on the host, in `upload` and
`download`, into staging buffers allocated once in the constructor and reused
on every call. The GPU transpose kernel (ch. 6 option 2) is deferred until
profiling shows packing matters.

Phase 2 changes: the flame solver stores one vector per grid point, so
`upload` will need a per-state-pointer variant, and the staging buffers become
pinned (`cudaMallocHost`) for `cudaMemcpyAsync` on a stream (guide ch. 14).
