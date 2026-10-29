# Profiling notes

What Nsight Compute says about the kernels, what was changed because of it,
and what is still open. All numbers are measured; each section says on which
GPU and build.

## formation_rates, CRECK 621 (M1.7), GTX 1650 Ti, 2026-10-22/26

Setup: laptop GTX 1650 Ti Max-Q (sm_75, 16 SMs, FP64 at 1/32 of FP32), WSL2,
CUDA 12.6, Release. Mechanism `creck2003_tot_ht_lt_soot_nox_621`
(621 species, 27829 reactions), N = 16384 states, second launch of
`bench_kinetics` (`--launch-skip 1`). Nsight locks the clocks at base
(SM 1.03 GHz), so its durations are longer than `bench_kinetics`' times.

```bash
ncu --set full -k regex:formation_rates_kernel --launch-skip 1 -c 1 -o creck621_laptop \
    build/bench_kinetics tests/kinetics/creck2003_tot_ht_lt_soot_nox_621/kinetics-compiled \
    --n 16384 --reps 1 --cpu-budget 0.1
ncu --import creck621_laptop.ncu-rep --page details      # or ncu-ui creck621_laptop.ncu-rep
```

### Before: block size from the occupancy API alone

The kernel uses 76 registers per thread, which limits an SM to 24 warps
(768 threads, theoretical occupancy 75%). `cudaOccupancyMaxPotentialBlockSize`
therefore returns 768, which is one block per SM. N = 16384 is then 22 blocks on
16 SMs: 16 run, then the last 6 run while 10 SMs are idle.

| Metric | Value |
|---|---|
| Grid × block | 22 × 768 |
| Duration | 842.9 ms |
| SM active cycles / elapsed cycles | 584 M / 872 M = 67% |
| FP64 pipe busy, % of active cycles | 85.8% |
| FP64 pipe busy, % of elapsed cycles | 57.5% |
| DRAM throughput | 28.4 GB/s (17.8% of peak) |
| L1 hit rate (all) / L2 hit rate | 65.5% / 70.5% |
| Local memory per thread (MaxNs = 640) | 15360 B (`c`, `g`, `wdot`) |
| Local loads: L1 hit rate | 32.7% |
| Local stores: L1 hit rate | 97.2% |
| Warp cycles per issued instruction | 63.7 |
| of which stalled on L1TEX (long scoreboard) | 53.6 (84%) |

Reading it:
- **The idle tail costs a third of the run.** The SMs are active only 67% of
  the elapsed time.
- **While an SM is active, the FP64 pipe is busy 86% of the time.** On this
  GPU the kernel is close to FP64-throughput bound. `exp`, `log` and `pow` in
  double precision are software sequences of FP64 instructions, not a
  hardware unit.
- **The stall reasons do not contradict this.** Most warps are waiting on
  L1TEX loads (local memory, plus the global mechanism tables), but with 24
  warps per SM there are enough ready ones to keep the narrow FP64 pipe busy.
  A stall reason says why a particular warp is not issuing. It only limits
  throughput when no other warp can issue instead.
- **The per-thread arrays do not fit anywhere on chip.** 15 KB per thread ×
  768 threads is about 11.5 MB per SM, against 64 KB of L1 per SM and 1 MB of
  L2. Two out of three local loads miss L1. The scattered `wdot[k]` updates
  read and write these arrays in mechanism order.

### Change: wave-aware block size (`block_size_for`, `src/Kinetics.cu`)

Blocks go to SMs as whole units, so the busiest SM gets `ceil(grid/SMs)` of
them. Among the block sizes that keep the occupancy API's resident threads per
SM, `block_size_for` picks the one that puts the fewest threads on the busiest
SM, and the largest block on ties. Everything comes from runtime queries (SM
count, warp size, occupancy), so the same code adapts on the A30.

On the laptop it picks 64 for N ≤ 1024 and 256 from N = 4096 up, for every
instance (all compile to 76 registers). This model was chosen after timing the
621 kernel at fixed block sizes:

| N \ block | 768 | 384 | 256 | 128 | 64 |
|---|---|---|---|---|---|
| 1024  | 238 | 124 | 97   | 75   | **63** |
| 4096  | 241 | 130 | **107** | 112 | 111 |
| 12288 | **278** | 283 | 285 | 305 | 305 |
| 16384 | 519 | 411 | **391** | 440 | 441 |
| 65536 | 1641 | 1540 | **1523** | 1657 | 1666 |

(kernel ms, median of 3; the bold entry is the one the model picks.)

### After (same profile, N = 16384)

| Metric | Before | After |
|---|---|---|
| Grid × block | 22 × 768 | 64 × 256 |
| Duration (Nsight, base clocks) | 842.9 ms | 581.6 ms |
| SM active / elapsed | 67% | 99% |
| FP64 pipe busy, % of elapsed | 57.5% | 81.5% |
| Achieved occupancy | 73.1% | 60.8% |

Achieved occupancy is lower because 64 blocks are still 1.33 waves. But the
last third now runs on all 16 SMs with 8 warps each, instead of on 6 SMs with
24 warps each.

`bench_kinetics` kernel time in ms (median of 5, laptop, Release, without MKL),
old → new:

| Mechanism | N = 256 | 1024 | 4096 | 16384 | 65536 |
|---|---|---|---|---|---|
| hydrogen | 0.88 → 0.26 | 2.47 → 0.26 | 2.49 → 0.87 | 4.94 → 3.33 | 11.9 → 10.6 |
| gri30 | 3.34 → 1.26 | 7.0 → 1.34 ¹ | 7.54 → 4.21 | 14.2 → 10.4 ¹ | 42.8 → 39.2 |
| creck 114 | 11.4 → 5.98 | 30.7 → 8.67 | 30.7 → 19.1 | 62.6 → 43.7 | 194 → 175 |
| creck 368 | 53.1 → 32.0 | 133 → 33.8 | 133 → 57.6 | 286 → 211 | 901 → 820 |
| creck 621 | 99.0 → 60.4 | 242 → 63.0 | 243 → 112 | 526 → 414 | 1750 → 1618 |

¹ Three repeated runs, because single runs were noisy at these points
(old 7.0–12.1 ms at N = 1024; one new run gave 16.3 ms at N = 16384, the
repeats 10.4–10.6).

### Still open

- **Small N.** At N ≤ 1024 the 621 kernel takes about 60 ms whatever the block
  size: one thread walks all 27829 reactions. Only a different thread mapping
  can do better, with several threads per state. This is the regime of the
  flame (hundreds of points).
- **The A30 is a different machine for this kernel.** Its FP64 rate is 1/2 of
  FP32 (1/32 here), so the FP64 limit that binds on the laptop should not bind
  there. Local memory latency and bandwidth are the likely limit instead.
  Profile there before choosing the thread mapping of the integrator kernels.
- **FP64 instruction count.** On the laptop, the remaining headroom is in
  issuing fewer FP64 instructions (`exp`/`log`/`pow` per reaction, recomputed
  terms), not in memory. Use the Source page (needs `-lineinfo`) to find
  where they come from.

## Host cost of `block_size_for` (after M3.3), GTX 1650 Ti, 2026-10-29

`batch_rhs` calls `block_size_for` on every launch, and CVODE launches it
thousands of times per solve. Each call made about 25 attribute and occupancy
queries, none of which depend on N.

### Change: cache the queries per (kernel, device) (`src/LaunchConfig.cuh`)

The first call for a kernel on a device stores the SM count, b0 and the
candidate blocks that keep b0's resident threads per SM. Later calls do
`cudaGetDevice`, a lookup under a shared lock, and the per-N loop over the
cached candidates, which is plain host arithmetic and picks the same block as
before. The key is the kernel's address, not its type: the `MaxNs` instances
of a kernel template share one function type but not their occupancy.
`tests/test_launch_config.cu` checks cached against uncached for five
kernel instances and five N, with the cache first filled from 8 threads.
With the cache keyed on the device alone, it reports 4806 mismatches.

### Measured (laptop: GTX 1650 Ti Max-Q, driver 576.88, CUDA 12.6, Release)

Host time per `block_size_for` call, from `test_launch_config` (2000 calls,
n = 16384): **5.2–5.7 µs uncached, 0.06 µs cached.**

`test_cvode_batch`, 200 states, rtol 1e-7, its own wall time (setup,
transfers and integration), two runs each. Step counts differ between
identical runs, so the time per `batch_rhs` launch is shown too:

| Batch | Before: wall, ms/launch | After: wall, ms/launch |
|---|---|---|
| H2/CO ignition | 10.92 s, 1.93; 10.16 s, 1.80 | 11.00 s, 1.92; 10.57 s, 1.88 |
| H2/CO burning | 11.13 s, 1.86; 11.50 s, 1.68 | 11.36 s, 1.80; 12.16 s, 1.82 |
| H2/CO mixed | 2.99 s, 1.83; 2.70 s, 1.66 | 3.23 s, 1.99; 2.94 s, 1.80 |
| GRI ignition | 29.37 s, 2.75; 27.85 s, 2.67 | 28.47 s, 2.67; 28.10 s, 2.69 |
| GRI burning | 43.01 s, 2.65; 43.01 s, 2.67 | 45.13 s, 2.68; 44.99 s, 2.70 |
| GRI mixed | 7.38 s, 2.66; 6.76 s, 2.63 | 7.26 s, 2.68; 6.93 s, 2.67 |

(Cold batches: 3–5 steps, under 0.08 s either way.)

`bench_kinetics` kernel time, median of 9, before → after: gri30 1.358 → 1.368
ms (N = 1024), 10.05 → 9.66 ms (16384); creck 621 64.30 → 64.25 ms (1024),
459.0 → 461.6 ms (16384).

Nsight Systems 2024.5.1, CUDA API trace of H2/CO ignition (200 states, rtol
1e-7), per CVODE step, before (993 steps) → after (969 steps):
`cudaStreamSynchronize` 35.7 → 35.4, `cudaLaunchKernel` 108.9 → 108.3,
`cudaMemcpyAsync` 60.3 → 59.8, `cudaMalloc` 4.36 → 4.30. The trace does not
record `cudaOccupancy*`, `cudaDeviceGetAttribute` or `cudaGetDevice`, so the
removed calls cannot be seen there. Under WSL2 it records no GPU kernel
activity either.

**No measurable difference end to end.** The saving is about 5.6 µs per
launch, about 0.3% of the 1.8–1.9 ms an H2/CO `batch_rhs` launch costs in
wall time, and below the run-to-run spread. In the trace before the change,
the CUDA API calls take 10.85 s of the 11.12 s run: `cudaStreamSynchronize`
73% of that (it includes the host waiting for the GPU), `cudaLaunchKernel`
14%, `cudaMemcpyAsync` 9.5% (after: 10.76 s of 10.89 s; 68%, 17%, 12%). Per
step: 36 syncs and 109 launches, 6 of them `batch_rhs`.
