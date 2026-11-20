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

## Option A kernels, GRI 3.0 (M3.5), GTX 1650 Ti, 2026-11-05

Why option A got 7 times slower per batch step for 4 times the states on
GRI ignition (22 ms at 4000, 157 ms at 16,000; `bench/README.md`, "Larger
batches and CRECK 114"). Laptop GTX 1650 Ti Max-Q, CUDA 12.6, Nsight Compute
2024.3.2, Release, WSL2; Nsight locks the clocks at base, so its durations
are longer than wall-clock ones. Datasets of `bench/run_ode_bench.sh`
(`bench/results/ode_data_20261104-2051/gri30_ignition_{4000,16000}.bin`).
The full reports of the last subsection are in `bench/results/ncu_20261105/`
(git-ignored).

```bash
# Time budget of the CVODE run: every kernel's duration in a window of 3000
# launches past the start, scaled to the run with CVODE's counters
ncu --metrics gpu__time_duration.sum --launch-skip 20000 --launch-count 3000 --kill on \
    --csv --page raw --log-file budget_16000.csv \
    build/test_cvode_batch tests/kinetics/gri30/kinetics-compiled gri30_ignition_16000.bin --max 1e300
# The LU kernels alone, one launch each, at n = 1000 ... 16000
ncu --metrics <list> -k regex:'lu_(setup|factor|solve)_kernel' -c 3 --kill on --csv --page raw \
    build/test_lu tests/kinetics/gri30/kinetics-compiled --dataset gri30_ignition_16000.bin --states <n>
```

### Where the time goes (CVODE, GRI ignition, state-major factors)

CVODE's counters hardly change with n (4000: 1,631 steps, 2,648 Newton
iterations, 225 LU setups, 46 Jacobians; 16,000: 1,531, 2,543, 205, 46), so
the extra time is in the cost of each launch. Per state and launch:

| Kernel | µs per state, n = 4000 | n = 16,000 | grid × block (4000 → 16,000) | Share at 16,000 |
|---|---|---|---|---|
| `lu_factor_kernel` | 16.9 | 46.1 | 16×256 → 16×1024 | 56% |
| `batch_rhs_kernel<64>` | 1.07 | 1.05 | 32×128 → 125×128 | 16% |
| `lu_solve_kernel<65>` | 0.39 | 0.93 | 16×256 → 16×1024 | 14% |
| `batch_jacobian_kernel<64>` | 22.6 | 25.0 | 16×256 → 32×512 | 9% |
| SUNDIALS (`scaleAddI`, vector kernels) | flat | flat | | 4% |

The kernels explain the wall time: estimated GPU time 24.9 ms per step at
4000 and 172.9 ms at 16,000 (base clocks), against 22 and 157 ms measured.
Only the two LU kernels slow down per state.

### The LU kernels alone (`test_lu`, state-major factors)

| n | grid × block | factor µs/state | L1 hit (global loads) | L2 hit | DRAM KB/state | DRAM GB/s (% of peak) | sectors/request | solve µs/state |
|---|---|---|---|---|---|---|---|---|
| 1000 | 16×64 | 10.8 | 81.5% | 88.5% | 224 | 20.7 (13%) | 19.8 | 0.47 |
| 2000 | 16×128 | 8.7 | 67.8% | 85.6% | 387 | 44.7 (28%) | 19.7 | 0.37 |
| 4000 | 16×256 | 17.4 | 39.3% | 75.2% | 779 | 44.8 (28%) | 19.8 | 0.40 |
| 8000 | 16×512 | 41.8 | 9.5% | 43.1% | 1,959 | 46.9 (29%) | 20.3 | 0.57 |
| 12000 | 47×256 | 43.9 | 6.7% | 40.7% | 2,065 | 47.0 (29%) | 20.5 | 0.64 |
| 16000 | 16×1024 | 47.3 | 2.9% | 37.7% | 2,222 | 46.9 (29%) | 20.6 | 0.92 |

Reading it:
- **The cost follows the threads per SM, not n.** `block_size_for` fills
  one wave, so the resident threads per SM grow with n up to 1024. With
  state-major factors every thread works in its own 12.3 KB (GRI, 1543
  doubles) and no two lanes share a sector, so the L1 a thread can reuse is
  64 KB divided by the threads on the SM: about 1 KB at 64 threads, 64 bytes
  at 1024. The L1 hit rate falls from 81% to 3% and the time per state
  follows it.
- **The factor moves 2.2 MB per state** through DRAM at 16,000 states,
  about 100 times the 23 KB it needs (read `M`, 11 KB; write `a`, 12.3 KB).
- **DRAM sits at 29% of peak**, so the scattered sectors, not the bandwidth,
  set the time. About 20 sectors per request: the index loads every lane
  shares (1 sector) averaged with the value loads (32, one per lane), a
  reading not checked separately.

### Change: entry-major factors (`SunLinSolLu.cu`, `tests/lu_eval.cu`)

`a[p*n + s]`, strides `(1, n)`; `M` stays state-major (CVODE's
`SUNMatrix_cuSparse`), `b` and `x` in the `batch_rhs` layout (`docs/layout.md`,
"LU factors of option A"). The 32 lanes of a warp now read one position of
32 neighbouring states, 256 contiguous bytes.

| n | factor µs/state | L1 hit | L2 hit | DRAM KB/state | DRAM GB/s (% of peak) | sectors/request | solve µs/state |
|---|---|---|---|---|---|---|---|
| 1000 | 8.1 | 52.1% | 54.5% | 160 | 19.7 (12%) | 5.9 | 0.40 |
| 2000 | 4.4 | 45.5% | 54.8% | 172 | 38.9 (24%) | 6.1 | 0.23 |
| 4000 | 3.0 | 31.6% | 47.9% | 280 | 94.3 (59%) | 6.2 | 0.21 |
| 8000 | 2.8 | 12.4% | 41.6% | 353 | 126.6 (80%) | 6.2 | 0.24 |
| 12000 | 3.4 | 8.6% | 35.9% | 400 | 119.1 (75%) | 6.2 | 0.24 |
| 16000 | 3.6 | 6.6% | 34.1% | 419 | 117.0 (73%) | 6.2 | 0.26 |

At 16,000 states the factor is 13 times faster per state (47.3 → 3.6 µs)
and the solve 3.6 times (0.92 → 0.26 µs). From 4000 states up both run at
73-80% of DRAM peak: they are now bandwidth bound, where before they were
bound by scattered sectors at 29%.

In CVODE (GRI ignition, ncu budget as above), per state and launch:

| Kernel | µs/state, n = 4000 | n = 16,000 | Share at 16,000 |
|---|---|---|---|
| `batch_rhs_kernel<64>` | 1.07 | 1.05 | 49% |
| `batch_jacobian_kernel<64>` | 22.2 | 25.0 | 18% |
| `lu_solve_kernel<65>` | 0.21 | 0.26 | 12% |
| `lu_factor_kernel` | 2.95 | 3.61 | 9% |
| SUNDIALS kernels | flat | flat | 12% |

Estimated GPU time per step: 13.9 ms at 4000, 56.4 ms at 16,000 (4.1 times
for 4 times the states); the wall times (19.4 and 86.7 s) match the
estimates (20.4 and 87.6 s). End-to-end tables: `bench/README.md`,
"Entry-major LU factors".

### Still open: what the full profiles say (16,000 GRI states, entry-major)

`--set full --import-source yes`, one launch each in `test_lu`. Both
kernels: achieved occupancy 97-98% (32 warps per SM, one block of 1024),
about 210 cycles between two instructions of a warp, DRAM 73% of peak.
Per source line (warp-stall samples and L2 sectors, from the SASS view):

| Kernel | Line | Stall samples | L2 sectors | Excess sectors | What |
|---|---|---|---|---|---|
| factor | `factor_lu` update `a[upd_dst[u]] -= l*a[q0+u]` | 52% | 78% | 0% | the elimination, coalesced |
| factor | `scatter_lu` `a[from_a[e]] = M[e*m_stride]` | 37% | 14% | 58% | reads CVODE's state-major `M` |
| factor | pivot division `l = a[p]/a[diag[k]]` | 7% | 3% | 0% | |
| solve | `v -= a[p]*z[lu_idx[p]]`, forward and back | 67% | 76% | 0% | `z` in local memory |
| solve | `x[perm[i]] = z[i]` and `b[perm[i]]` | 24% | 20% | 73% | state-major CVODE vectors |

Nsight's rules on these reports estimate 27% (long scoreboard), 12% (DRAM
load pattern) and, for the solve, LG-throttle and local-memory speedups.
Those estimates are per kernel, overlap (they describe the same stalls) and
assume the stall can be removed; with DRAM already at 73% of peak, hiding
latency cannot gain much more than the remaining bandwidth. The open items,
none measured:

- **The update traffic of the factor** (line `upd_dst`): 419 KB per state
  from DRAM against 23 KB needed, because a U row is re-read every time it
  is used and a warp's factors (1543 positions × 256 B ≈ 395 KB, arithmetic)
  do not stay in L1 or the 1 MB L2. Cutting it needs a mapping that keeps a
  state's factors on chip (12.3 KB of shared memory per GRI state; CRECK
  621 has 70,887 positions, 567 KB, which does not fit): the thread-mapping
  question of the per-state integrator (M3.6).
- **The scatter from CVODE's `M`**: 37% of the factor's stall samples on
  14% of its sectors, more than half of them wasted. A block could read its
  states' `M` coalesced through shared memory (a transpose) before the
  scatter.
- **The solve's state-major `b`, `x` and local `z`**: the same transpose for
  `b` and `x`; `z` (65 doubles per thread for GRI) in shared memory needs
  smaller blocks.
- **Fewer threads per SM**: the factor costs 2.8 µs per state at 512
  threads per SM (n = 8000) and 3.6 at 1024 (n = 16,000). Capping the
  resident threads may gain part of that; not tried.
- **Amdahl**: the LU kernels are 21% of the GPU time at 16,000 GRI states.
  `batch_rhs` (49%, flat per state; not profiled here, while
  `formation_rates` on CRECK 621 above is FP64-bound on this GPU) and `batch_jacobian` (18%) are now the larger
  shares, and on the mixed batches the step count of one CVODE for the whole
  batch (options B and C, M3.7) outweighs any kernel.

### Change: batched updates in `factor_lu` (`src/LUFactorDevice.cuh`)

The SASS of the update loop (`a[upd_dst[u]] -= l*a[q0+u]`) issues the loads
of update u+1 only after the store of update u: both are in `a`, and the
compiler cannot prove they do not alias, so each warp has one update in
flight and waits a memory round trip per update. They never alias (sources
in row k, destinations in row i > k, distinct columns), so `factor_lu` now
loads `LU_UPDATE_BATCH` = 4 updates (sources and destinations) before
storing them. Same arithmetic in the same order: `test_lu`'s bit-for-bit
check against `batch_lu_setup` passes. `test_lu`, GRI, entry-major, factor
µs per state (registers 42 → 50):

| n | one at a time | batch of 4 | batch of 8 | DRAM % of peak (batch of 4) |
|---|---|---|---|---|
| 1000 | 8.1 | **4.4** | 4.6 | 23% |
| 4000 | 3.0 | **2.1** | 2.1 | 78% |
| 8000 | 2.8 | 2.8 | 2.7 | 79% |
| 16000 | 3.6 | 3.6 | 3.5 | 73% |

It helps up to 4000 states, where DRAM was not saturated, and changes
nothing above, where the traffic is the limit. Batches of 8 are no better
(62 registers). End to end (one run each, step counts vary between runs):
H2/CO ignition 4000 8.09 → 8.03 s, GRI ignition 4000 19.4 → 20.7 s (1,459 →
1,493 steps, 192 → 228 LU setups), CRECK 114 ignition 1000 51.3 → 42.4 s
(21.3 against 24.3 ms per step).

Tried and dropped: a dense work row in shared memory for row i (column j
at `w[j*blockDim + tid]`), so an update reads one `u_kj` from global
memory instead of three accesses. DRAM traffic falls from 415 to 163 KB
per state at every n, but the row takes `8 (ns+1)` bytes of shared memory
per thread (432 B for GRI), which leaves 4 warps per SM: 2.5 µs per state
at 4000 and 16,000 (blocks of 32, 64 and 128 alike; 96: 3.3-3.6), better
than the batch only above about 8000 states, about 4% of the GRI 16,000
CVODE run. It does not fit for CRECK 368 and 621 (2.9 and 5 KB per row,
over the 64 KB per SM with one warp per block).

### Change: the Jacobian entry-major in CVODE (`jac`, `entry_to_state_major`)

`batch_jacobian` adds each reaction's contributions into `J`, a scattered
read-modify-write per entry. Into CVODE's state-major block matrix that is
the access pattern the LU factors had. The same kernel in both layouts
(`test_jacobian`, GRI states, ncu at base clocks):

| n | layout | µs per state | DRAM KB per state | DRAM % of peak | FP64 pipe, % of active cycles | L1 hit |
|---|---|---|---|---|---|---|
| 4000 | state-major | 23.1 | 940 | 26% | 10% | 41% |
| 4000 | entry-major | **5.4** | 215 | 25% | 44% | 65% |
| 16000 | state-major | 25.7 | 1,068 | 26% | 9% | 25% |
| 16000 | entry-major | **3.8** | 268 | 44% | 62% | 54% |

Entry-major, the kernel becomes FP64-bound instead of waiting on memory.
`jac` (`src/CvodeBatch.cu`) now runs `batch_jacobian` into an entry-major
scratch array (`n × nnz(J)` doubles, 175 MB for GRI at 16,000 states) and
`entry_to_state_major` (`src/Jacobian.cuh`, a 32 × 32 shared-memory tiled
transpose) copies it into the matrix. `test_jacobian` checks that the copy
equals the state-major `J` bit for bit on all five mechanisms. In CVODE (GRI
ignition, time budget as above): 88.8 → 21.4 ms per Jacobian at 4000 states,
399.5 → 60.7 ms at 16,000, plus 0.9 and 3.8 ms for the copy (0.24 µs per
state).

End to end, with the batched `factor_lu` updates of the previous subsection
(`bench/README.md`, "Entry-major Jacobian and batched LU updates"): per batch
step, GRI ignition 16,000 55.8 → 44.8 ms, GRI burning 16,000 54.4 → 44.8,
CRECK 114 burning 4000 50.0 → 42.4, CRECK 114 cold 4000 271 → 174; H2/CO,
whose Jacobian is cheap, within run-to-run spread (3.5 → 4.6 to 13.2 → 12.1
ms).

## Option C kernel, H2/CO (M3.6), GTX 1650 Ti, 2026-11-13

`rosw_integrate_kernel<32>` (`src/RoswBatch.cu`, commit 101433a), one launch
on the H2/CO batches of 4000 states built with the bench recipe
(`make_reference ... --n 4000 --rtol 1e-7 --atol-Y 1e-12 --atol-T 1e-6`).
Nsight Compute 2024.3.2, base clocks, so durations are longer than the wall
times of a normal run. Reports in `bench/results/ncu_20261113/` (git-ignored);
the per-line one needs a build with `-lineinfo` (`build-prof`,
`-DCMAKE_CUDA_FLAGS=-lineinfo`, which does not change the generated code).

```bash
ncu --set full -k regex:rosw_integrate_kernel -c 1 -o rosw_h2_burning_4000 \
    build/test_rosw_batch tests/kinetics/hydrogen/kinetics-compiled <burning_4000.bin> --twin 0 --max 1e9
ncu --section SourceCounters --section WarpStateStats --import-source yes \
    -k regex:rosw_integrate_kernel -c 1 -o rosw_h2_burning_4000_src build-prof/test_rosw_batch ...
ncu --metrics smsp__thread_inst_executed_per_inst_executed.ratio,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum \
    -k regex:rosw_integrate_kernel -c 1 --csv --page raw --log-file <out.csv> build/test_rosw_batch ...
```

Launch: 32 blocks of 128 threads (`block_size_for`), 131 registers per
thread, 3,424 B stack frame. Registers limit an SM to 3 blocks (theoretical
occupancy 37.5%); 32 blocks on 16 SMs are 0.67 of a wave.

### Active lanes: states that finish early

Average threads active per executed instruction, and warps active:

| Batch (4000 states) | Duration (ncu) | Active lanes of 32 | Warps active (of peak) |
|---|---|---|---|
| ignition | 10.0 s | 21.2 | 24.4% |
| burning | 3.61 s | 13.5 | 22.5% |
| mixed | 5.45 s | **1.27** | 5.6% |

On burning, branch efficiency is 99.98% and the active lanes are the same
(13.3–13.5) in every source file of the kernel (RHS, Jacobian, LU,
integrator loop): the integrator's code paths do not diverge, the lanes are
lost to states that have already reached `dt`. On mixed (1% igniting) the
GPU time is almost all one lane per warp: the igniting states' hundreds of
steps, each in a warp of otherwise finished cold states. This is the open
M3.6 item (active-set compaction or a work queue); the lane counts bound
what it can recover on this layout: about 32/13.5 on burning, more on mixed.

### Within a warp: latency-bound, not throughput-bound

Full profile, burning:

| Metric | Value |
|---|---|
| Compute (SM) throughput | 56.7% |
| FP64 pipe, of active cycles | 59.7% (highest pipe); 18% of the FP64 roofline peak |
| Memory throughput (DRAM) | 19.6%, 31.5 GB/s |
| L1 / L2 hit rate | 63.0% / 65.8% |
| Cycles with no eligible warp | 91.6% (0.09 eligible of 1.87 active warps per scheduler) |
| Warp cycles per issued instruction | 22.3, of which 16.3 (73%) long-scoreboard stalls |
| Achieved occupancy | 22.6% (theoretical 37.5%, limited by registers) |

Long-scoreboard stalls (waiting on a global or local load) are 74.9% of all
stall samples. By source file of the inlined device code:

| File | Stall samples | Local-memory sectors |
|---|---|---|
| `KineticsDevice.cuh` (rates inside RHS and Jacobian) | 47.5% | 57.5% |
| `JacobianDevice.cuh` | 32.2% | 11.4% |
| `LUFactorDevice.cuh` | 12.7% | 18.8% |
| `ThermoDevice.cuh` | 3.2% | 0.0% |
| `RoswBatch.cu` (the integrator loop) | 3.0% | 8.5% |
| `ReactorDevice.cuh` | 1.2% | 3.9% |

Top lines: the forward rate constant `exp(lnA + beta lnT - EoverR/T)`
(`KineticsDevice.cuh:19`, 7.7%, and its call site :261, 5.4%), the
concentration products `nu[j] * x[idx[j]]` (:159, 4.1%), the equilibrium
constant (:25, 3.4%), the Jacobian's scatter into `J` (`JacobianDevice.cuh`
:225 and :236, 2.4% and 2.5%); 83–96% of each line's samples are long
scoreboard. ncu also flags local loads and stores as poorly coalesced and
23% of global sectors as excessive.

Reading: with at most 3 blocks per SM and a quarter of the warps active, each
scheduler has under two warps, so the latency of the mechanism-table loads
(`lnA`, `beta`, `EoverR`, stoichiometry) and of the local arrays (`c`, `w`
in the rates, the stages) is not hidden. The FP64 pipe is the busiest one
even so, at 1:32 of FP32 on this GPU: removing the stalls would make the
kernel FP64-bound here, not much faster.

### Still open

- Lanes: states that finish early (the M3.6 item above). Answered by
  warp-per-state (next section): a persistent grid draws states from a queue.
- Occupancy: measured 2026-11-17, does not pay. `__launch_bounds__(128, 4)`
  and `(128, 5)` made the Solid-gas-88 Fatehi batch 3.7% and 4.8% slower
  (`docs/rosenbrock.md`, "What did not pay").
- The same profile on the A30 (FP64 at half the FP32 rate), where the FP64
  ceiling is much higher and the latency matters more.

## Option C, warp-per-state, Solid-gas-88, GTX 1650 Ti, 2026-11-17

`rosw_warp_kernel` (`src/RoswBatch.cu`, device functions in
`src/RoswWarpDevice.cuh`, now `src/WarpStateDevice.cuh`) on the first 1024 cells of the Fatehi half
134065-2 (Solid-gas-88, ns 87; rtol 1.19e-5, atol 1e-10, jacobian age 1).
Nsight Compute 2024.3.2, `-lineinfo` build, one launch, base clocks:

```bash
ncu --section SourceCounters --section SpeedOfLight --import-source yes -k regex:rosw_warp_kernel -c 1 \
    -o warp build-prof/test_rosw_batch <Solid-gas-88 kinetics> fatehi-134065-2.bin --states 1024 \
    --twin 0 --max 1e300 --rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10
ncu -i warp.ncu-rep --page source --csv --print-source cuda,sass > warp.csv   # stalls per line
```

Each profile pointed at the next change (the wall times of each version:
`docs/rosenbrock.md`, "Warp-per-state"):

| Version | Duration (ncu) | What the profile showed |
|---|---|---|
| first: atomics into shared `wdot` and global `J`, binary search of the pattern | 4.08 s | `J` about 33% of stall samples (`pattern_find`, nested net-coefficient loops, atomics), RHS 30% (shared `atomicAdd` on doubles 9.5%, plus 7.6% inside the atomic itself), LU factor 18% (three dependent global loads per elimination) |
| `wdot` gathered, `J` scatter map, pivots in shared memory | 2.59 s | LU factor 38% (update line 18%, `l = a_ik / u_kk` 17%), shuffles 8%; FP64 pipe busy |
| `1/u_ii` per row, column-oriented solves (and a dense row for the factor) | 2.17 s | FP64 pipe 59% of active cycles; rate code with 8 to 12 active lanes of 32 (`Thread Instructions Executed / Instructions Executed`): neighbouring lanes take reactions with other branches |
| reactions sorted by code path | 1.72 s | rate code 23 to 29 lanes; FP64 pipe 49%; `wdot` gather at 4.1 lanes and 17% of instructions (H, OH in hundreds of reactions), `J`-to-`y` pass at 8.9 lanes (rows of very different lengths) |
| chunked gather, flat `J`-to-`y` pass | | (not profiled; wall time 8.79 to 7.76 s on all 8071 cells) |

Last profile, by function (stall samples, instructions, average active
lanes per executed instruction):

| Part | Stalls | Instructions | Lanes |
|---|---|---|---|
| `warp_factor_lu` | 25.7% | 28.3% | 26.4 |
| rate formulas (`KineticsDevice.cuh`) | 18.0% | 12.9% | 23.1 |
| `jacobian_reaction` | 11.8% | 9.8% | 18.8 |
| `warp_solve_lu` | 11.1% | 8.8% | 22.7 |
| `wdot` gather (then fixed) | 10.8% | 17.0% | 4.1 |
| `J` to `y` (then fixed) | 8.0% | 9.6% | 8.9 |

Reading: on this GPU a warp is limited by FP64 throughput as soon as its
lanes are busy, so warp-per-state pays where lanes would otherwise idle
(states that finish early, a whole GPU for 200 states) and costs where 32
lanes repeat one computation (divisions, reductions) or split over branches.
The LU factor is now the largest part: its eliminations are sequential within
a row (one `__syncwarp` each). Still open: level scheduling of the rows
(independent rows on different lanes), and the profile on the A30.

## Options A and C on the A30, Nsight Systems, 2026-11-18

On the A30 there are no counters (`ERR_NVGPUCTRPERM`), so this is a CUDA
trace only. Job 652750 is in `bench/README.md`, "Nsight Systems on the A30:
fixed costs and launch shapes", with the data in
`bench/results/nsys_c_652750/`. It found three things:

- **CUDA's lazy module loading costs 15 to 186 ms per process.** For option
  C it lands at `warp_launch`'s occupancy query, inside `rosw_batch`'s timed
  region. For A it lands at the first launch. On H2/CO cold at 4000 states,
  C's kernel takes 2.5 ms of a 152 ms wall time. A solver that stays in one
  process pays it once. The benchmarks pay it on every run, so short runs
  need `CUDA_MODULE_LOADING=EAGER` or a warm-up call before they can be
  compared.
- **Option C runs 5 to 8 warps per SM, out of 64.** At 186 registers a warp
  takes 6,144 registers, and the register file is split into four quarters
  of 16,384, one per scheduler, which a warp cannot straddle: 2 warps per
  quarter, 8 per SM, whatever the block size (one-warp blocks measured
  2026-11-19, below). At 368 and 621 species, shared memory limits it first: 8(6 ns + 3)
  bytes per state against 164 KB, which gives 8 warps on CRECK 368 and 5 on
  CRECK 621. Whether this limits speed needs stall counters, which only the
  laptop gives, and its FP64 is 1:32.
- **In option A, SUNDIALS' `scaleAddIKernelBCSR` takes 13 to 16% of the GPU
  time**, 4.5 to 5.8 ms per setup on Fatehi. That is half the cost of
  `lu_factor_warp_kernel` (10 to 11 ms), only to form `I - gamma J`. The
  rest: RHS 28 to 33%, factor 27 to 34%, solve 12 to 16%, Jacobian 5 to 6%,
  CVODE's vector kernels about 4%.

Done 2026-11-19: `I - gamma J` assembled inside the factor
(`docs/cvode_batch.md`, "Fused setup"; 11% on a Fatehi half on the laptop).
Tried 2026-11-19, laptop (GTX 1650 Ti, Release, Fatehi 134065-2 at the
run's tolerances): one-warp blocks (`-DROSW_WARPS_PER_BLOCK=1`) change
nothing. ncu gives 8 warps per SM either way (Block Limit Registers 8 blocks
of one warp), and the wall time is 5.16 to 5.19 s against 5.16 to 5.18 s (3
runs each, same counters). On the same run, ncu: no eligible warp in 91.5%
of cycles, 72% of the cycles between issues in Long Scoreboard (L1TEX), DRAM
throughput 19%, L1 hit rate 59%, L2 79%, 11.5 of 32 bytes used per global
load sector, no local memory (`STACK:0 LOCAL:0`): latency-bound on global
loads, not bandwidth-bound.

Fewer registers, same day and laptop: `-DROSW_MIN_BLOCKS_PER_SM=B` puts
`__launch_bounds__(ROSW_WARPS_PER_BLOCK * 32, B)` on `rosw_warp_kernel`
(`src/RoswBatch.cu`, off by default). Three variants:

| Build flags | Registers | Stack | Warps/SM, Solid-gas-88 |
|---|---|---|---|
| none (baseline) | 187 (202 at 8, 16 lanes) | 0 | 8 |
| `MIN_BLOCKS=3` | 168 | 0 | 12 |
| `MIN_BLOCKS=4` | 128 | 120 to 128 B | 12 (shared memory: 3 blocks of 4 warps) |
| `WARPS_PER_BLOCK=1 MIN_BLOCKS=16` | 128 | 120 to 128 B | 15 (shared memory) |

Wall times, fastest of 3 alternated runs, `CUDA_MODULE_LOADING=EAGER`, same
steps, attempts and errors in every variant (Fatehi at the run's tolerances,
the others at rtol 1e-7):

| Workload | Baseline | 168 registers | 128, one-warp blocks |
|---|---|---|---|
| Fatehi 134065-2, Solid-gas-88 | 5.18 s | 4.38 s (-15%) | 4.22 s (-19%) |
| H2/CO ignition, 4,000 states (8 lanes) | 11.97 s | 11.17 s (-7%) | 10.93 s (-9%) |
| GRI burning, 4,000 states | 16.60 s | 14.94 s (-10%) | 15.64 s (-6%) |
| CRECK 114 ignition, 1,000 states | 11.95 s | 12.02 s (+1%) | 11.27 s (-6%) |

`MIN_BLOCKS=4` with 4-warp blocks (12 warps, with spills) ran 4.46 to
4.52 s on Fatehi, slower than 168 registers. On CRECK 114 shared memory
already limits 4-warp blocks to 8 warps, so 168 registers change nothing
there; one-warp blocks reach 11. Both kept variants pass the 12 warp-kernel
`rosw_batch` tests on H2/CO and GRI (twin step for step). On the A30: next
section.

Then the shared scratch aliased (same day; `docs/layout.md`, "Per-state
work of option C"): `c`, `g`, `h`, `row` and `z` share one region of `3 ns`
doubles, `8 (4 ns + 1)` bytes per state instead of `8 (6 ns + 3)`. Same
counters and errors, all 35 `rosw` ctests pass. On its own it changes nothing
where registers limit (4-warp blocks, uncapped); with one-warp blocks and 128
registers, shared memory no longer limits on the laptop: 16 warps per SM on
Solid-gas-88 (was 15) and CRECK 114 (was 11). Fastest of 3 alternated runs,
that variant before and after:

| Workload | Before | Aliased | Against the uncapped 4-warp baseline above |
|---|---|---|---|
| Fatehi 134065-2 | 4.25 s | 4.19 s (-1%) | -19% |
| H2/CO ignition, 4,000 | 10.92 s | 10.86 s (-1%) | -9% |
| GRI burning, 4,000 | 15.31 s | 14.40 s (-6%) | -13% |
| CRECK 114 ignition, 1,000 | 11.09 s | 10.39 s (-6%) | -13% |

On the A30, all four builds side by side: next section.

Open (the kernels are the user's): the LU factor's chain of
dependent index loads per elimination (`lu_idx[p]`, then `diag[k]` and
`lu_ptr[k+1]`, then `lu_idx[q]` and `a[q]`); level scheduling of the LU rows
(above).

## Option C launch shape on the A30, 2026-11-19 (job 662801)

Job 662801 (`ode_final.sge` and `build_variants.sh`, both kept with the
data in `bench/results/ode_final_662801/`, git-ignored) ran four builds of
`test_rosw_batch` on node-c-2 (A30, sm_80, driver 565.57.01, Release,
`CUDA_MODULE_LOADING=EAGER`, Jacobian age 20, lanes by `auto_lanes`). No
other process used the GPU, and the SM clock stayed at 1440 MHz. Registers
of `rosw_warp_kernel` on sm_80, from cuobjdump:

| Build | Source and flags | Block | Registers | Stack |
|---|---|---|---|---|
| prev | 4eb7336 (before the shared-scratch aliasing) | 4 warps | 186 | 0 |
| base | e43ab85, no flags | 4 warps | 188 | 0 |
| lb3 | e43ab85, `-DROSW_MIN_BLOCKS_PER_SM=3` | 4 warps | 168 | 0 |
| w1lb16 | e43ab85, `-DROSW_WARPS_PER_BLOCK=1 -DROSW_MIN_BLOCKS_PER_SM=16` | 1 warp | 128 | 120 B |

Workloads: the six Fatehi halves (Solid-gas-88, 8,071 cells, run's
tolerances, 3 runs) and the synthetic batches of jobs 652698 and 652729
(cold, ignition, burning, mixed; rtol 1e-7; 2 runs). The builds alternate
run by run. Every build gives the same steps, attempts, Jacobians and
maximum errors on every dataset, so the differences are the kernel's alone.
Times are the sum, over the group, of each dataset's fastest run; the ratios
are geometric means of the per-dataset ratios.

| Group | prev | base | lb3 | w1lb16 | base / prev | lb3 / base | w1lb16 / base |
|---|---|---|---|---|---|---|---|
| Fatehi, 6 halves | 3.40 s | 3.28 s | 2.86 s | **2.43 s** | 0.96 | 0.89 | **0.77** |
| H2/CO, 4,000 | 3.63 s | 3.54 s | 3.00 s | **2.64 s** | 1.00 | 0.92 | 0.88 |
| H2/CO, 16,000 | 13.66 s | 13.10 s | 11.00 s | **9.63 s** | 0.96 | 0.93 | 0.86 |
| GRI 3.0, 4,000 | 6.09 s | 5.90 s | 5.25 s | **4.77 s** | 1.06 | 0.90 | 0.85 |
| GRI 3.0, 16,000 | 21.19 s | 20.54 s | 17.67 s | **15.65 s** | 0.98 | 0.94 | 0.87 |
| CRECK 114, 4,000 | 24.37 s | 23.49 s | 21.35 s | **20.07 s** | 0.96 | 0.91 | 0.87 |
| CRECK 114, 16,000 | 83.42 s | 80.22 s | 70.83 s | **65.34 s** | 0.96 | 0.92 | 0.88 |
| CRECK 368, 4,000 | 221.0 s | 186.7 s | **185.8 s** | 188.2 s | 0.86 | 1.02 | 1.03 |
| CRECK 368, 16,000 | 773.8 s | 643.5 s | **629.8 s** | 638.3 s | 0.85 | 1.01 | 1.02 |
| CRECK 621, 4,000 | 548.0 s | **427.0 s** | 430.2 s | 437.9 s | 0.81 | 1.00 | 1.03 |

Fatehi per half, fastest of 3 (s):

| Half | prev | base | lb3 | w1lb16 |
|---|---|---|---|---|
| 134064-1 | 0.225 | 0.215 | 0.201 | 0.178 |
| 134064-2 | 0.959 | 0.923 | 0.792 | 0.667 |
| 134065-1 | 0.233 | 0.226 | 0.206 | 0.180 |
| 134065-2 | 0.952 | 0.919 | 0.790 | 0.663 |
| 134066-1 | 0.215 | 0.208 | 0.193 | 0.171 |
| 134066-2 | 0.817 | 0.787 | 0.680 | 0.572 |

- **w1lb16 is the fastest build up to CRECK 114**: 23% faster than base on
  Fatehi (19% on the laptop, above) and 12 to 15% on H2/CO, GRI and
  CRECK 114. On CRECK 368 and 621 it is 2 to 3% slower than base.
- **The mixed batches go the other way**: w1lb16 is up to 11% slower than
  base on the mixed batches (CRECK 114 at 16,000: 2.86 against 2.58 s; only
  H2/CO at 16,000 is 1% faster), and lb3 ranges from 3% faster to 13% slower. They take few attempts for their wall time,
  so a few slow states at the end set it. Fewer registers and spills make
  each state slower, which only pays when the extra warps keep the SM busy.
- **The shared-scratch aliasing (base / prev) pays on the large mechanisms**:
  14 to 19% on CRECK 368 and 621, about 4% elsewhere. On CRECK 621 it raises
  the shared-memory limit from 5 warps per SM to 8 (from the formula of
  `docs/layout.md`, with the A30's 164 KB per SM). On CRECK 368 the limit
  stays at 8 warps (shared memory before, registers after), so the gain there
  would have to come from elsewhere. One possibility, not tested, is the L1 cache. On
  sm_80, L1 and shared memory are one array, so 8 × 11.8 KB of shared memory
  instead of 8 × 17.7 KB leaves more L1 for the global loads the kernel waits
  on. The A30 gives no counters to check.

**Default since 2026-11-20: w1lb16.** `ROSW_WARPS_PER_BLOCK` defaults to 1
and `ROSW_MIN_BLOCKS_PER_SM` to 16 (`src/RoswBatch.cu`; `0` turns the
register cap off). `-DROSW_WARPS_PER_BLOCK=4 -DROSW_MIN_BLOCKS_PER_SM=0`
gives back the former default. Fatehi is the Phase 4 workload, and the loss
on CRECK 368 and 621 is 2 to 3%. Choosing the launch shape at run time by
mechanism size (two instantiations of the kernel) would recover that loss,
but it is not done. On the laptop, the new default builds all three lane
instantiations at 128 registers with 120 B of stack.

The same job timed option A's fused setup on the A30: `docs/cvode_batch.md`,
"Fused setup".
