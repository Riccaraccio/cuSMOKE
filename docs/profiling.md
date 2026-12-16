# Profiling notes

What Nsight Compute and Nsight Systems say about the kernels, what was changed
because of it, and what is still open. All numbers are measured; each section
says on which GPU and build. The laptop is a GTX 1650 Ti Max-Q (sm_75, 16 SMs,
FP64 at 1:32 of FP32, WSL2, CUDA 12.6, Release); Nsight Compute locks its
clocks at base, so its durations are longer than wall-clock ones. The A30
(sm_80, 56 SMs, FP64 at 1:2) refuses performance counters
(`ERR_NVGPUCTRPERM`): there only Nsight Systems traces are available.
Raw reports are in `bench/results/` (git-ignored).

## formation_rates, CRECK 621, laptop

Mechanism `creck2003_tot_ht_lt_soot_nox_621` (621 species, 27829 reactions),
N = 16384 states, second launch of `bench_kinetics`:

```bash
ncu --set full -k regex:formation_rates_kernel --launch-skip 1 -c 1 -o creck621_laptop \
    build/bench_kinetics tests/kinetics/creck2003_tot_ht_lt_soot_nox_621/kinetics-compiled \
    --n 16384 --reps 1 --cpu-budget 0.1
```

With the occupancy API's block size alone (768 threads, 76 registers, one
block per SM), N = 16384 was 22 blocks on 16 SMs: the last 6 ran while 10 SMs
idled, and the SMs were active 67% of the elapsed time. While active, the FP64
pipe was busy 86% of the time: on this GPU the kernel is close to
FP64-throughput bound (`exp`, `log` and `pow` in double precision are software
sequences of FP64 instructions). Most warps wait on L1TEX loads (the
per-thread arrays `c`, `g`, `wdot` are 15 KB per thread at MaxNs = 640 and do
not fit on chip), but with 24 warps per SM there are enough ready ones to keep
the narrow FP64 pipe busy.

**Change: wave-aware block size** (`block_size_for`, `src/LaunchConfig.cuh`).
Blocks go to SMs as whole units, so the busiest SM gets `ceil(grid/SMs)` of
them. Among the block sizes that keep the occupancy API's resident threads per
SM, `block_size_for` picks the one that puts the fewest threads on the busiest
SM, and the largest block on ties. Everything comes from runtime queries. On
the 621 profile: 64 × 256 instead of 22 × 768, SM active 99% of elapsed
(was 67%), FP64 pipe 81.5% of elapsed (was 57.5%), 582 ms instead of 843 ms.

`bench_kinetics` kernel time in ms (median of 5, laptop, without MKL),
occupancy-only block → wave-aware block:

| Mechanism | N = 256 | 1024 | 4096 | 16384 | 65536 |
|---|---|---|---|---|---|
| hydrogen | 0.88 → 0.26 | 2.47 → 0.26 | 2.49 → 0.87 | 4.94 → 3.33 | 11.9 → 10.6 |
| gri30 | 3.34 → 1.26 | 7.0 → 1.34 | 7.54 → 4.21 | 14.2 → 10.4 | 42.8 → 39.2 |
| creck 114 | 11.4 → 5.98 | 30.7 → 8.67 | 30.7 → 19.1 | 62.6 → 43.7 | 194 → 175 |
| creck 368 | 53.1 → 32.0 | 133 → 33.8 | 133 → 57.6 | 286 → 211 | 901 → 820 |
| creck 621 | 99.0 → 60.4 | 242 → 63.0 | 243 → 112 | 526 → 414 | 1750 → 1618 |

**Host cost.** `block_size_for` caches its queries per (kernel address,
device) (`tests/test_launch_config.cu` checks cached against uncached): 5.2–5.7
µs per call uncached, 0.06 µs cached. End to end in CVODE this is below the
run-to-run spread (about 0.3% of a 1.8 ms H2/CO `batch_rhs` launch).

Open:

- **Small N.** At N ≤ 1024 the 621 kernel takes about 60 ms whatever the block
  size: one thread walks all 27829 reactions. Only several threads per state
  can do better. This is the regime of the flame (hundreds of points).
- **FP64 instruction count.** On the laptop the remaining headroom is in
  issuing fewer FP64 instructions (`exp`/`log`/`pow` per reaction), not in
  memory. On the A30 (FP64 at 1:2) memory latency is the likely limit instead.

## Option A kernels, GRI 3.0, laptop

Option A's per-batch-step cost grew 7× for 4× the states on GRI ignition (22
ms at 4000, 157 ms at 16,000). CVODE's counters hardly change with n, so the
extra time was per launch, and an Nsight Compute time budget of the CVODE run
(`--metrics gpu__time_duration.sum` over 3000 launches, scaled with CVODE's
counters) showed that only the two LU kernels slowed down per state:

```bash
ncu --metrics gpu__time_duration.sum --launch-skip 20000 --launch-count 3000 --kill on \
    --csv --page raw --log-file budget_16000.csv \
    build/test_cvode_batch tests/kinetics/gri30/kinetics-compiled gri30_ignition_16000.bin --max 1e300
```

**Change: entry-major LU factors** (`a[p*n + s]`, `docs/layout.md`, "LU
factors of option A"). With state-major factors every thread works in its own
12.3 KB and no two lanes share a sector, so the L1 a thread can reuse is 64 KB
divided by the threads on the SM; the L1 hit rate fell from 81% at 1000 states
to 3% at 16,000, and the factor moved 2.2 MB per state through DRAM against 23
KB needed. Entry-major, the 32 lanes of a warp read one position of 32
neighbouring states. `test_lu`, factor and solve µs per state:

| n | factor, state-major | factor, entry-major | solve, state-major | solve, entry-major | DRAM % of peak, entry-major |
|---|---|---|---|---|---|
| 1000 | 10.8 | 8.1 | 0.47 | 0.40 | 12% |
| 4000 | 17.4 | 3.0 | 0.40 | 0.21 | 59% |
| 16000 | 47.3 | 3.6 | 0.92 | 0.26 | 73% |

From 4000 states up both kernels are bandwidth bound.

**Change: batched updates in `factor_lu`.** The compiler could not prove that
the loads of update u+1 do not alias the store of update u, so each warp had
one update in flight. They never alias, so `factor_lu` loads
`LU_UPDATE_BATCH` = 4 updates before storing them (same arithmetic, same
order, bit for bit): 8.1 → 4.4 µs per state at 1000 states, 3.0 → 2.1 at 4000,
no change above, where DRAM is the limit. A dense work row in shared memory
cut DRAM traffic from 415 to 163 KB per state but left 4 warps per SM and does
not fit CRECK 368 and 621: dropped.

**Change: the Jacobian entry-major in CVODE.** `batch_jacobian`'s scattered
read-modify-writes into CVODE's state-major block matrix had the access
pattern the LU factors had. `jac` (`src/CvodeBatch.cu`) now writes an
entry-major scratch array and `entry_to_state_major` (a 32 × 32 tiled
transpose) copies it into the matrix: 23.1 → 5.4 µs per state at 4000 states,
25.7 → 3.8 at 16,000; the kernel becomes FP64-bound. Per batch step end to end,
GRI ignition 16,000 went from 55.8 to 44.8 ms.

Open (16,000 GRI states, per source line): the factor's update traffic (419 KB
per state from DRAM against 23 KB needed, because a warp's factors do not stay
in L1 or L2), the scatter from CVODE's state-major `M` (37% of the factor's
stall samples, more than half its sectors wasted; a shared-memory transpose
would help), and the solve's state-major `b`, `x`.

## Option C, thread-per-state, H2/CO, laptop

`rosw_integrate_kernel<32>` on H2/CO batches of 4000 states: 131 registers,
37.5% theoretical occupancy. Average active lanes per executed instruction:
21.2 of 32 on ignition, 13.5 on burning, 1.27 on mixed. Branch efficiency is
99.98% on burning: the lanes are lost to states that have already reached
`dt`, not to divergence. Within a warp the kernel is latency-bound (no eligible
warp in 91.6% of cycles, 73% of the cycles between issues in long-scoreboard
stalls on the mechanism tables and local arrays), and the FP64 pipe is still
the busiest one at 1:32. This is what led to the warp-per-state kernel with a
persistent grid and a state queue, which keeps lanes busy.

## Option C, warp-per-state, Solid-gas-88, laptop

`rosw_warp_kernel` on the first 1024 cells of the Fatehi half 134065-2
(Solid-gas-88, ns 87, rtol 1.19e-5, atol 1e-10, Jacobian age 1), `-lineinfo`
build:

```bash
ncu --section SourceCounters --section SpeedOfLight --import-source yes -k regex:rosw_warp_kernel -c 1 \
    -o warp build-prof/test_rosw_batch <Solid-gas-88 kinetics> fatehi-134065-2.bin --states 1024 \
    --twin 0 --max 1e300 --rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10
ncu -i warp.ncu-rep --page source --csv --print-source cuda,sass > warp.csv   # stalls per line
```

Each profile pointed at the next change:

| Version | Duration (ncu) | What the profile showed |
|---|---|---|
| atomics into shared `wdot` and global `J`, binary search of the pattern | 4.08 s | `J` about 33% of stall samples, RHS 30% (shared `atomicAdd` on doubles), LU factor 18% (three dependent global loads per elimination) |
| `wdot` gathered, `J` scatter map, pivots in shared memory | 2.59 s | LU factor 38%, shuffles 8%; FP64 pipe busy |
| `1/u_ii` per row, column-oriented solves | 2.17 s | rate code with 8 to 12 active lanes of 32: neighbouring lanes take reactions with other branches |
| reactions sorted by code path | 1.72 s | rate code 23 to 29 lanes; `wdot` gather at 4.1 lanes (H, OH in hundreds of reactions), `J`-to-`y` pass at 8.9 lanes |
| chunked gather, flat `J`-to-`y` pass | | wall time 8.79 to 7.76 s on all 8071 cells |

On this GPU a warp is limited by FP64 throughput as soon as its lanes are busy,
so warp-per-state pays where lanes would otherwise idle (states that finish
early, few states) and costs where 32 lanes repeat one computation or split
over branches. On the full Fatehi half with one-warp blocks (no register cap;
8 warps per SM, as with 4-warp blocks): no eligible warp in 91.5% of cycles, 72% of the cycles between
issues in long scoreboard, DRAM 19%, 11.5 of 32 bytes used per global load
sector, no local memory: latency-bound on global loads.

Open: the LU factor is the largest part (26% of stall samples). Its
eliminations are sequential within a row, with a chain of dependent index
loads per elimination (`lu_idx[p]`, then `diag[k]` and `lu_ptr[k+1]`, then
`lu_idx[q]` and `a[q]`); level scheduling of the rows would put independent
rows on different lanes.

## A30, Nsight Systems: fixed costs, occupancy, option A's kernels

Nsight Systems of CUDA 12.6, `--trace=cuda`, node-c-2.

- **CUDA's lazy module loading costs 15 to 186 ms per process.** For option C
  it lands at `warp_launch`'s occupancy query, the first use of
  `rosw_warp_kernel`, inside `rosw_batch`'s timed region; for A at its first
  launch. On H2/CO cold at 4000 states, C's kernel takes 2.5 ms of a 152 ms
  wall time. A solver that stays in one process pays it once; the benchmarks
  set `CUDA_MODULE_LOADING=EAGER` to move it out of the timed region.
  Everything else in `rosw_batch`'s host side takes about 4 ms.
- **Option C runs 5 to 8 warps per SM, out of 64**, with the former 4-warp
  blocks and no register cap. At 186 registers a warp takes 6,144 registers,
  and the register file is split into four quarters of 16,384, one per
  scheduler, which a warp cannot straddle: 2 warps per quarter, 8 per SM,
  whatever the block size. At 368 and 621 species the shared memory per state
  limited it first (5 warps on CRECK 621 before the scratch was aliased).
- **Option A on `WarpBatch`**, a hard Fatehi half (81 steps, 18 setups, 2
  Jacobians), share of the GPU time: `rhs_warp_kernel` 33% (2.2 ms per call),
  `lu_factor_warp_kernel` 27% (10 ms), `lu_solve_warp_kernel` 16% (1.1 ms),
  SUNDIALS' `scaleAddIKernelBCSR` 13% (4.5 to 5.8 ms, only to form
  `I - gamma J`), `jacobian_warp_kernel` 6%, CVODE's vector kernels about 4%.
  This led to the fused setup (`docs/cvode_batch.md`).

## Option C launch shape

`ROSW_WARPS_PER_BLOCK` and `ROSW_MIN_BLOCKS_PER_SM` (`src/RoswBatch.cu`) set
the block size and `__launch_bounds__` of `rosw_warp_kernel`. Builds compared
on the A30 (node-c-2, sm_80, Release, `CUDA_MODULE_LOADING=EAGER`, Jacobian
age 20, lanes by `auto_lanes`):

| Build | Flags | Block | Registers (sm_80) | Stack |
|---|---|---|---|---|
| base | none | 4 warps | 188 | 0 |
| lb3 | `-DROSW_MIN_BLOCKS_PER_SM=3` | 4 warps | 168 | 0 |
| w1lb16 | `-DROSW_WARPS_PER_BLOCK=1 -DROSW_MIN_BLOCKS_PER_SM=16` | 1 warp | 128 | 120 B |

Every build gives the same steps, attempts, Jacobians and maximum errors on
every dataset, so the differences are the kernel's alone. Sum over each group
of each dataset's fastest run (Fatehi: 3 runs, run's tolerances; synthetic
cold/ignition/burning/mixed batches: 2 runs, rtol 1e-7); ratios are geometric
means of the per-dataset ratios:

| Group | base | lb3 | w1lb16 | w1lb16 / base |
|---|---|---|---|---|
| Fatehi, 6 halves | 3.28 s | 2.86 s | **2.43 s** | **0.77** |
| H2/CO, 4,000 | 3.54 s | 3.00 s | **2.64 s** | 0.88 |
| H2/CO, 16,000 | 13.10 s | 11.00 s | **9.63 s** | 0.86 |
| GRI 3.0, 4,000 | 5.90 s | 5.25 s | **4.77 s** | 0.85 |
| GRI 3.0, 16,000 | 20.54 s | 17.67 s | **15.65 s** | 0.87 |
| CRECK 114, 4,000 | 23.49 s | 21.35 s | **20.07 s** | 0.87 |
| CRECK 114, 16,000 | 80.22 s | 70.83 s | **65.34 s** | 0.88 |
| CRECK 368, 4,000 | 186.7 s | **185.8 s** | 188.2 s | 1.03 |
| CRECK 368, 16,000 | 643.5 s | **629.8 s** | 638.3 s | 1.02 |
| CRECK 621, 4,000 | **427.0 s** | 430.2 s | 437.9 s | 1.03 |

- w1lb16 is the fastest build up to CRECK 114 (23% on Fatehi, 12 to 15%
  elsewhere) and 2 to 3% slower on CRECK 368 and 621. The laptop agrees (19%
  on a Fatehi half).
- On the mixed batches w1lb16 is up to 11% slower than base: they take few
  attempts for their wall time, so a few slow states at the end set it, and
  fewer registers make each state slower.
- Aliasing the shared scratch (`docs/layout.md`, "Per-state work of option C")
  paid 14 to 19% on CRECK 368 and 621 against the build before it, about 4%
  elsewhere.

**Default: w1lb16** (`ROSW_WARPS_PER_BLOCK` = 1, `ROSW_MIN_BLOCKS_PER_SM` = 16;
`0` turns the register cap off). `-DROSW_WARPS_PER_BLOCK=4
-DROSW_MIN_BLOCKS_PER_SM=0` gives back the uncapped 4-warp shape. Choosing the
launch shape at run time by mechanism size would recover the 2 to 3% on the
largest mechanisms; not done.
