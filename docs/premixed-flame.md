# Premixed flame 1D with GPU chemistry (Phase 2, 2026-12-01)

OpenSMOKE++'s `PremixedLaminarFlame1D` with its chemistry on the GPU through
cuSMOKE's C API. The flame keeps its grid, transport and Newton/DAE solvers on
the CPU. cuSMOKE supplies two things:

- the rates of every grid point, in one batch per residual call (M2.1–M2.2);
- the chemistry part of the block-tridiagonal Jacobian, in one batch per
  Jacobian (M2.4).

Not to be confused with `docs/flames.md`, which is the sandbox's laminar-flame
dumps replayed as batch-reactor datasets.

**Result (A30, CRECK 114):** 1.85× faster than OpenSMOKE++ v0.23.0 as it is,
with the same converged flame. Of that, 1.39× comes from the split Jacobian on
the CPU alone. Against that split CPU baseline the GPU gives 1.33×, the whole
Amdahl ceiling: the chemistry is down to 2.4% of the run, and transport (54%)
and the solver's own work (42%) remain on the CPU. GRI: 1.35×, of which the
GPU gives 1.13× over its baseline. H2/CO: no gain.

**Larger mechanisms (A30, CRECK 368 and 621):** the same flames again. On
CRECK 621 the run is 1.39× faster than v0.23.0, of which 1.33× is the split
on the CPU alone; the GPU adds 1.05× against a ceiling of 1.06×. Transport
grows like Ns² and takes 71% of the run, so chemistry's share, and the GPU's
ceiling, fall as the mechanism grows. The 621 case (stoichiometric
n-heptane with soot, OpenSMOKE++'s tutorial 08a) forms no soot, so its soot
output cannot compare CPU and GPU. The node's load makes the CRECK 368 wall
times unreliable.

## Where the code is

| What | Where |
|---|---|
| Flame solver with the hook | `~/OpenSMOKEppSolvers-cusmoke`, branch `cusmoke-flame` from tag `v0.23.0` of OpenSMOKEppSolvers |
| Jacobian hook (M2.4) | `~/OpenSMOKEpp-cusmoke`, branch `cusmoke-flame` from tag `v0.23.0` of OpenSMOKE++ (`source/math/SplitJacobianHook.h`, the two `KernelTridiagonalBlock.hpp`) |
| C API entry point | `cusmoke_source_terms` (`include/cusmoke/cusmoke.h`, API version 2), ctest `capi_sources_<mech>` |
| Cases | `bench/flame/<mech>/input.dic`: FlameSpeed, fuel/air, φ = 1, 300 K, 1 atm, cuSMOKE's own preprocessed mechanisms; CRECK 621 is n-heptane at 298 K with radiation and Polimi soot (OpenSMOKE++'s tutorial 08a) |
| Tools | `bench/flame/run_flame.sh` (one run), `timing_pass.sh` (CPU, warp, thread in sequence), `sge_flame_timing.sh` (the same on the A30), `compare_flames.py` (S_L, profiles and soot against a reference), `summarize.py` (timers table) |

Why v0.23.0: v0.24's flame includes `MOM/MOM.hpp`, a soot method-of-moments
library that is not public. The flame changes from v0.23 to v0.24 are all
soot models. v0.23.0 is the last tagged release, and it matches the
OpenSMOKE++ that cuSMOKE is validated against.

### Building

The flame needs CEQ (`~/CEQ/build/ceq.a`), libgfortran after it on the link
line, and MKL. On the laptop that is `/opt/intel/oneapi/mkl/2026.2`; the
2025.3 install has libraries but no headers. Two fixes to v0.23.0's CMake are
on the branch:

- the `blocktdsge` Fortran library (`dgeblttrf/s`), whose sources are in the
  tree but were never built;
- MKL's include path (`${BLAS_DIR}/include`).

A third fix corrects a typo in `test/BatchReactor_test.cmake` that stops
configuring.

```bash
cd ~/OpenSMOKEppSolvers-cusmoke
GF=$(gcc -print-file-name=libgfortran.so)
MKLROOT=/opt/intel/oneapi/mkl/2026.2 OpenSMOKEpp_ROOT=$HOME/OpenSMOKEpp-cusmoke \
OpenSMOKEpp_Tutorials_ROOT=$HOME/OpenSMOKEppTutorials \
cmake -S . -B build-cusmoke -DCMAKE_BUILD_TYPE=Release -DOPENSMOKE_USE_CEQ=ON \
  "-DCEQ_LIBRARIES=$HOME/CEQ/build/ceq.a;$GF" -DOPENSMOKE_USE_MKL=ON \
  -DBLAS_DIR=/opt/intel/oneapi/mkl/2026.2 \
  -DOPENSMOKE_USE_CUSMOKE=ON -DCUSMOKE_ROOT=$HOME/cuSMOKE
cmake --build build-cusmoke --target OpenSMOKEpp_PremixedLaminarFlame1D.sh -j1
cp ~/OpenSMOKEppSolvers/build/license.dat build-cusmoke/
```

`OPENSMOKE_USE_CUSMOKE` links `libcusmoke_c.so` into the flame only. The
header is CUDA-free, so OpenSMOKEppSolvers needs no nvcc. Compiling the
flame's one translation unit takes about 2.6 GB of RAM.

### Dictionary keys (PremixedLaminarFlame1D)

| Key | Meaning |
|---|---|
| `@cuSMOKE true` | rates and heat release on the GPU (`cusmoke_source_terms`), one call per `Properties()` |
| `@cuSMOKEKernel warp\|thread` | warp per point (default) or thread per point |
| `@cuSMOKECheck N` | every N calls, compare with OpenSMOKE++'s rates (not timed) |
| `@SplitJacobian true` | M2.4: chemistry part of the Jacobian from one batch of perturbed states (GPU with `@cuSMOKE`, else CPU) |

`@KineticsModifier` is refused together with `@cuSMOKE`: the GPU reads the
mechanism from `kinetics.xml` and cannot apply a modifier.

`Properties()` always times its parts: thermo, transport, kinetics and, with
cuSMOKE, the GPU's host, copy and kernel times. The timers are printed at the
end of the run.

## M2.0: CPU reference flames

Laptop (i7-1065G7, serial: `OMP_NUM_THREADS=MKL_NUM_THREADS=1`, Release, MKL
2026.2), pristine v0.23.0 binary (`bin-reference/`):

| Mechanism | Species / reactions | S_L [cm/s] | Grid points |
|---|---|---|---|
| H2/CO (`hydrogen`) | 21 / 62 | 212.126028 | 142 |
| GRI 3.0 | 53 / 325 | 37.503943 | 218 |
| CRECK C1–C3 HT | 114 / 1999 | 37.066942 | 253 |

With `@cuSMOKE false`, the hooked binary writes a `Solution.final.out`
identical byte for byte to the pristine one (H2/CO). The hook changes nothing
on the CPU path.

## M2.1–M2.2: rates on the GPU

`Properties()` loops over the points for thermo and transport as before.
Instead of each point's kinetics it makes one `cusmoke_source_terms` call after
the loop:

- states `(Y, T)` per point, `P`;
- results: `MW_k wdot_k` into `omega_` and `Q·(1 − heat loss)` into `Q_`.

The call passes `rho = cp = 1` to the reactor RHS, so its output is
`MW_k wdot_k` and `Q` themselves. This is exact because the rates take their
concentrations from P, T and Y only, as `c_tot x_k`, the flame's own formula.

The call queues the copies and the kernel on the default stream and
synchronizes once. CUDA events time the copies and the kernel.

**Agreement.** The ctest `capi_sources_<mech>` compares the GPU rates with
OpenSMOKE++'s on flame-like states: unnormalized Y, a few slightly negative
traces. Errors are in units of the gross rates, as in `test_kineticsload`.
Both kernels are within 1.3e-13 for every mechanism, H2/CO to CRECK 621.

Inside the flame, `@cuSMOKECheck 20` compared every 20th call over whole runs.
Errors are scaled by each species' peak |omega| over the flame:

| Mechanism | Calls checked | omega | Q |
|---|---|---|---|
| H2/CO | 480 | 2.4e-12 | 3.3e-14 |
| GRI | 864 | 4.6e-10 | 1.9e-14 |

The only points excluded are those outside the rates' documented bounds, where
the two differ by design: T is clamped to [200, 5000] K, and Y_k > 1 is taken
as 1. In the H2/CO run that was 21 points, all at T = 199.9 K during the first
fixed-temperature stage.

The converged flames match the CPU reference with either kernel:

- same S_L to all 10 printed digits;
- same grid;
- largest |Y − Y_ref| below 7e-11 of each species' peak;
- largest |T − T_ref| 0 K.

## M2.3: timings and Amdahl (laptop)

Runs: `bench/flame/timing_pass.sh` with `RUNS="cpu gpu-warp gpu-thread split-cpu split-gpu split-gpujac"`.
Hardware: GTX 1650 Ti Max-Q (FP64 at 1/32 of FP32) and i7-1065G7, serial,
Release, 2026-12-01. Data: `bench/results/flame_20261201/timing/`
(git-ignored), table by `summarize.py`. Times are in seconds, summed over the
whole run.

- **Properties** is the whole of `Properties()`: thermo + transport +
  kinetics.
- **Kinetics** is the rates of the residual: the CPU loop, or the whole GPU
  call.
- **Blocks** is the chemistry part of the split Jacobians (`ChemistryJacobianBegin`).

| Mechanism | Run | Wall | Properties | Transport | Kinetics | of which GPU kernel | Blocks |
|---|---|---|---|---|---|---|---|
| H2/CO | cpu | 5.6 | 2.66 | 0.95 | 1.50 | | |
| | gpu-warp | 10.9 | 6.81 | 1.06 | 5.53 | 2.26 | |
| | gpu-thread | 12.4 | 8.33 | 1.00 | 7.11 | 3.99 | |
| | split-cpu | 3.9 | 1.46 | 0.64 | 0.67 | | 0.08 |
| | split-gpu | 7.5 | 4.00 | 0.84 | 2.98 | 1.20 | 0.07 |
| | split-gpujac | 5.1 | 2.07 | 0.92 | 0.95 | | 0.10 |
| GRI | cpu | 51.7 | 30.97 | 12.78 | 17.08 | | |
| | gpu-warp | 59.9 | 36.42 | 14.13 | 21.09 | 12.40 | |
| | gpu-thread | 72.8 | 49.01 | 14.20 | 33.58 | 25.42 | |
| | split-cpu | 40.0 | 19.17 | 11.57 | 6.57 | | 1.84 |
| | split-gpu | 47.4 | 22.91 | 12.88 | 8.90 | 5.02 | 2.17 |
| | split-gpujac | 53.0 | 25.34 | 15.39 | 8.54 | | 2.95 |
| CRECK 114 | cpu | 421.5 | 306.88 | 111.19 | 190.66 | | |
| | gpu-warp | 365.4 | 236.85 | 122.09 | 109.88 | 87.72 | |
| | gpu-thread | 478.1 | 355.70 | 115.92 | 235.18 | 213.96 | |
| | split-cpu | 350.9 | 185.70 | 127.92 | 51.63 | | 37.04 |
| | split-gpu | 453.0 | 247.33 | 184.58 | 53.70 | 44.59 | 16.62 |
| | split-gpujac | 388.6 | 221.07 | 151.68 | 62.11 | | 18.75 |

**The laptop is not a quiet machine.** Transport is the same CPU work in every
run of a mechanism. It still varies from 11.6 to 15.4 s on GRI and from 111 to
185 s on CRECK 114, the same session's load and thermal throttling. Wall-time
differences under about 30% between runs are therefore not significant here.
The per-part timers carry the conclusions below; the A30 runs (next
section) are the definitive numbers.

What the laptop shows:

1. **Rates per residual call on the GPU (M2.2) lose on small mechanisms.** A
   call holds Np ≈ 50–150 points. On this GPU it costs about 0.5–1.2 ms,
   mostly latency: the copies (about 0.3 ms of WSL2 queueing and transfer per
   call) and a grid of 100 warps on an otherwise empty GPU. H2/CO kinetics
   goes from 1.5 to 5.5 s and GRI from 17.1 to 21.1 s. At CRECK 114 the
   rates of one point are expensive enough that the warp kernel wins: kinetics
   from 191 to 110 s, wall from 421 to 365 s. The thread kernel loses
   everywhere. The roadmap expected this: "a flame has only hundreds of
   points".

2. **Most of the kinetics was in the Jacobian.** One block-tridiagonal
   Jacobian is 3·(Ns+2) residual calls (342 for CRECK 114), each evaluating
   the rates at every point, while the perturbation of a group changes the
   chemistry of only a third of the points. The split (M2.4) evaluates each
   point once per perturbed unknown instead, (Ns+2)·(Np−2) states in one
   batch. On the CPU alone this takes the rates of the whole run from 191 s
   to 52 + 37 = 89 s (CRECK 114) and from 17.1 to 8.4 s (GRI). That is
   **split-cpu, the fair CPU baseline** for any GPU claim: 1.3–1.4× faster
   than OpenSMOKE++ as is, with no GPU.

3. **Past the split, the GPU's share is small.** Each CRECK 114 split
   Jacobian is one batch of 12.8 thousand states on average, up to about 29
   thousand on the final grid. The blocks then take 17 s
   on the GPU against 37 s on the CPU (with the GPU's figure including that
   run's load). What remains is:
   - the residual's rates outside Jacobians (52 s on the CPU, about the same
     on the GPU per call);
   - transport (110–130 s), all on the CPU;
   - everything else outside `Properties()`: diffusion fluxes, derivatives,
     the block LU and the DAE/NLS bookkeeping, about 128 s of the 351 s of
     split-cpu (165 s outside `Properties()`, less the 37 s of blocks).

   **Amdahl:** with all the chemistry free, split-cpu on CRECK 114 would
   still take about 262 s. The GPU can win at most 1.34× over the fair CPU
   baseline on this flame, and the laptop's GPU wins far less.

## M2.3 on the A30 (job 671157)

`bench/flame/sge_flame_timing.sh` (1 slot, `qalter`ed from 16: the node's
slots were full of single-core jobs) on node-c-2: A30, EPYC 9684X, Release,
serial CPU, 2026-12-02. The flame was built on the cluster from the same two
`cusmoke-flame` commits, with MKL 2025.3 and linked `--as-needed`, since the
compute nodes have no `libconfig++`. Data: `bench/results/flame_a30_671157/`
(git-ignored).

`test_capi_sources` passes first on this GPU, with errors around 1e-13 as on
the laptop. The warp kernel takes 0.09, 0.12 and 0.52 ms for 500 states of
H2/CO, GRI and CRECK 114; the thread kernel takes 43, 9.5 and 14 ms.

Every run converges to the same flame as the A30's own `cpu` run and the
laptop's reference:

- same S_L to 10 digits;
- same grid;
- profiles within 2e-10 of each species' peak (H2/CO, GRI) and within 3e-5
  for the trace HO2CHO (CRECK 114).

The node ran other users' CPU jobs at load 176–192 throughout. That load was
steady: transport, the same CPU work in every run, varies only from 155 to
161 s on CRECK 114 and from 15.2 to 15.5 s on GRI across the six
configurations. Comparisons between runs are reliable, but the absolute CPU
times are those of a loaded node: slower than the laptop's i7 per core on
CRECK 114 (535 s against 421 s).

Times in seconds; columns as in the laptop table.

| Mechanism | Run | Wall | Properties | Transport | Kinetics | of which GPU kernel | Blocks |
|---|---|---|---|---|---|---|---|
| H2/CO | cpu | 4.6 | 2.32 | 0.93 | 1.26 | | |
| | gpu-warp | 4.9 | 2.06 | 0.85 | 1.09 | 0.54 | |
| | gpu-thread | 6.0 | 3.23 | 0.86 | 2.24 | 1.72 | |
| | split-cpu | 4.6 | 2.02 | 1.00 | 0.87 | | 0.11 |
| | split-gpu | 4.7 | 1.79 | 0.87 | 0.79 | 0.42 | 0.03 |
| | split-gpujac | 4.2 | 1.88 | 0.89 | 0.87 | | 0.04 |
| GRI | cpu | 47.4 | 30.69 | 15.25 | 14.76 | | |
| | gpu-warp | 35.9 | 19.43 | 15.20 | 3.55 | 1.71 | |
| | gpu-thread | 49.3 | 33.57 | 15.27 | 17.62 | 15.77 | |
| | split-cpu | 39.6 | 21.94 | 15.19 | 6.06 | | 1.56 |
| | split-gpu | 35.0 | 17.75 | 15.48 | 1.56 | 0.75 | 0.38 |
| | split-gpujac | 38.8 | 21.98 | 15.23 | 6.07 | | 0.39 |
| CRECK 114 | cpu | 535.3 | 407.18 | 161.08 | 242.35 | | |
| | gpu-warp | 298.2 | 176.95 | 155.33 | 18.61 | 12.03 | |
| | gpu-thread | 435.4 | 312.61 | 155.81 | 153.77 | 147.32 | |
| | split-cpu | 384.2 | 218.58 | 159.15 | 56.11 | | 38.78 |
| | split-gpu | 288.7 | 163.96 | 156.15 | 4.62 | 2.99 | 2.42 |
| | split-gpujac | 341.9 | 215.61 | 156.28 | 55.95 | | 2.96 |

**Speedups over OpenSMOKE++ v0.23.0 as it is** (`cpu`, wall):

| Mechanism | split-cpu (no GPU) | gpu-warp | split-gpu | split-gpu over split-cpu |
|---|---|---|---|---|
| H2/CO | 0.98× | 0.93× | 0.98× | 1.00× |
| GRI | 1.20× | 1.32× | **1.35×** | 1.13× |
| CRECK 114 | 1.39× | 1.80× | **1.85×** | **1.33×** |

On H2/CO every configuration falls within about 10% of the others
(split-gpujac 4.2 s, gpu-thread 6.0 s). At 4.6 s in all and 1.3 s of
kinetics, there is nothing to win.

What the A30 changes from the laptop:

1. **The rates are nearly free on the GPU.** On CRECK 114 the rates of the
   whole run go from 242 s (CPU) to 18.6 s with one GPU call per residual
   (13×). With the split they go from 56 + 39 = 95 s (split-cpu) to
   4.6 + 2.4 = 7.0 s (split-gpu, 13.5×). A residual call costs 0.57 ms
   (0.37 kernel, 0.15 copies), against a CPU's 7.4 ms for the same ~112
   points. Even per call, without the split, the GPU now wins on GRI (14.8 →
   3.6 s) as well as on CRECK 114.

2. **The fair baseline is still split-cpu,** and against it the GPU gives
   1.33× on CRECK 114 and 1.13× on GRI. That is the Amdahl ceiling, reached:
   split-cpu with zero chemistry would take 384 − 95 = 289 s on CRECK 114,
   and split-gpu takes 288.7 s.

3. **What is left is not chemistry.** Of split-gpu's 289 s on CRECK 114:
   - transport: 156 s (54%), on the CPU;
   - the rest outside `Properties()`: 122 s (42%), the diffusion fluxes,
     derivatives, the block LU and the DAE/NLS bookkeeping;
   - all chemistry together: 7 s (2.4%).

   Any further gain must come from transport and from that rest, not from the
   rates.

4. **With chemistry on the GPU the split hardly matters.** gpu-warp (298 s)
   and split-gpu (289 s) are within 3% on CRECK 114, because the Jacobian's
   chemistry calls are already cheap on the GPU. The split is what the *CPU*
   needs.

## Larger mechanisms on the A30 (jobs 671711–671716)

Two more cases, run 2026-12-02/03:

- **CRECK 368** (368 species, 14462 reactions): CH4/air, φ = 1, 300 K,
  1 atm, as the other cases.
- **CRECK 621** (621 species, 27829 reactions): n-heptane/air, φ = 1, 298 K,
  1 atm, with radiation and OpenSMOKE++'s Polimi soot post-processing. These
  are the conditions and soot settings of OpenSMOKE++'s tutorial
  `08a-soot-with-radiation`, on cuSMOKE's own preprocessed mechanism.

`bench/flame/sge_flame_timing.sh` ran one job per configuration (cpu,
split-cpu) and one job for both GPU configurations (split-gpu, then
gpu-warp). Each job had 1 slot. The CRECK 368 GPU job ran on node-c-1, the
other five on node-c-2: A30, EPYC 9684X, Release, serial CPU, the same
builds as job 671157. Data: `bench/results/flame_a30_67171{1..6}/`
(git-ignored), compared with `compare_flames.py` against each mechanism's
`cpu` run.

### Same flame

`test_capi_sources` passed at the start of every job, within 2e-13. Every
configuration converges to the same flame as its mechanism's `cpu` run:

- S_L 37.05029343 cm/s (368) and 40.42210261 cm/s (621) in every run,
  relative differences at most 2.5e-12;
- same grid, 255 and 337 points;
- |T − T_ref| at most 1e-9 K;
- species: scaled by each species' peak, the largest difference is 5.6e-4
  (368) and 1.6e-2 (621). Both are traces whose peak mass fraction is 5e-13
  or less; no species differs by more than 6e-13 in absolute terms. Over the
  species that peak above 1e-8, the largest is 2.3e-8 (368) and 5.0e-6 (621,
  C4H71-O). split-cpu differs from cpu as much as the GPU runs do.

### Soot: this flame makes none

The tutorial's flame is stoichiometric, and it forms no soot. The soot mass
fraction peaks at 5.3e-17, the volume fraction at 2.7e-20, the number
density at about 5 particles/cm³. In every run the volume fraction peaks
in the cold, unburnt gas (298–300 K), in two of them at the inlet itself: it
is noise.

Largest difference from the `cpu` run in `Solution.soot.out`, scaled by the
`cpu` run's peak:

| Quantity | Peak | split-cpu | gpu-warp | split-gpu |
|---|---|---|---|---|
| PAH, 1–2 rings (mass fraction) | 1.2e-5 | 5.5e-10 | 9.9e-10 | 4.5e-10 |
| PAH, 3–4 rings | 5.1e-12 | 6.3e-6 | 3.3e-6 | 5.2e-6 |
| PAH, more than 4 rings | 9.5e-15 | 0.12 | 0.24 | 0.22 |
| Soot (mass fraction) | 5.3e-17 | 0.31 | 0.56 | 0.32 |
| Soot volume fraction | 2.7e-20 | 0.49 | 0.78 | 0.51 |

The agreement follows the size of the quantity: every mass-fraction column
differs by 3e-17 to 7e-15 in absolute terms, below the trace species above. The
CPU's own split run differs from the plain CPU run as much as the GPU runs
do. The soot of this flame therefore says nothing about the GPU. A CPU
against GPU comparison of soot needs a flame that soots: a rich one, not
run yet. `compare_flames.py` compares `Solution.soot.out` and the particle
size distribution whenever both runs have them.

### Timings

Both nodes ran other users' CPU jobs throughout, at load 169–179 (node-c-2)
and 187 (node-c-1) out of 192. Unlike job 671157, the load was not steady.
Transport is the same CPU work in every run of a mechanism, yet it varied
from 4694 to 7031 s on CRECK 368 (50%) and from 31467 to 34932 s on CRECK 621
(11%). The wall-time ratios on CRECK 368 are therefore not significant, and
those on CRECK 621 hold to about 10%. The per-part timers carry the
conclusions.

Times in seconds; columns as in the tables above.

| Mechanism | Run | Wall | Properties | Transport | Kinetics | of which GPU kernel | Blocks |
|---|---|---|---|---|---|---|---|
| CRECK 368 | cpu | 14788 | 11590 | 7031 | 4509 | | |
| | gpu-warp | 7217 | 5062 | 4778 | 251.0 | 229.7 | |
| | split-cpu | 7572 | 4959 | 4694 | 230.1 | | 482.6 |
| | split-gpu | 8848 | 6196 | 6126 | 23.4 | 19.1 | 26.1 |
| CRECK 621 | cpu | 63148 | 49634 | 34932 | 14540 | | |
| | gpu-warp | 44966 | 32814 | 31467 | 1208.7 | 993.4 | |
| | split-cpu | 47447 | 32780 | 32014 | 614.1 | | 2153.5 |
| | split-gpu | 45276 | 32559 | 32345 | 61.1 | 51.0 | 179.3 |

**Speedups over OpenSMOKE++ v0.23.0 as it is** (`cpu`, wall):

| Mechanism | split-cpu (no GPU) | gpu-warp | split-gpu | split-gpu over split-cpu | Ceiling over split-cpu |
|---|---|---|---|---|---|
| CRECK 368 | 1.95× | 2.05× | 1.67× | 0.86× (load) | 1.10× |
| CRECK 621 | 1.33× | 1.40× | 1.39× | 1.05× | 1.06× |

The ceiling is split-cpu's wall time over the same run without its chemistry
(kinetics + blocks).

1. **The rates are again nearly free on the GPU.** With one GPU call per
   residual, the rates of the whole run go from 4509 to 251 s on CRECK 368
   (18×) and from 14540 to 1209 s on CRECK 621 (12×). With the split, from
   713 to 49.5 s (14×) and from 2768 to 240 s (11.5×). A CRECK 621 residual
   call (152 points on average) costs 5.9 ms of kernel and 0.9 ms of copies.

2. **The GPU still reaches its ceiling, but the ceiling is low.** On CRECK
   621 split-gpu is 1.05× faster than split-cpu, against a ceiling of 1.06×.
   On CRECK 368 the ceiling is 1.10×. The measured 0.86× there is the load:
   split-gpu's transport alone took 1432 s more than split-cpu's.

3. **Transport is the run.** Of split-gpu's 45276 s on CRECK 621:
   - transport: 32345 s (71%), on the CPU;
   - the rest outside `Properties()`: 12538 s (28%);
   - all chemistry together: 240 s (0.5%).

4. **Most of the gain over v0.23.0 comes from the split, on the CPU.** On
   CRECK 621 the split alone gives 1.33× of split-gpu's 1.39×.

### Chemistry's share falls as the mechanism grows

Cost per point of the `cpu` runs on the A30 (the only runs that evaluate
every point's rates on the CPU), in µs. For CRECK 368 and 621 the transport
column gives the range over the four runs, because of the load.

| Mechanism | Species / reactions | Kinetics | Transport | Kinetics ÷ transport |
|---|---|---|---|---|
| H2/CO | 21 / 62 | 2.4 | 1.8 | 1.4 |
| GRI | 53 / 325 | 9.3 | 9.6 | 1.0 |
| CRECK 114 | 114 / 1999 | 66 | 44 | 1.5 |
| CRECK 368 | 368 / 14462 | 421 | 439–657 | 0.64–0.96 |
| CRECK 621 | 621 / 27829 | 564 | 1242–1355 | 0.42–0.45 |

Transport per point grows like Ns²: from CRECK 114 by 10–15× at 368 species
(Ns² gives 10.4×) and by 28–31× at 621 (29.7×). Kinetics grows more slowly
than the number of reactions: 6.4× for 7.2× the reactions at 368 species,
8.6× for 13.9× at 621.

The earlier outlook here predicted that chemistry's share of a split-cpu run
would stay near CRECK 114's, and with it the GPU's ceiling. The measurements
say otherwise. The share of split-cpu falls from 25% (CRECK 114) to 9.4%
(368) and 5.8% (621), and the GPU's ceiling over split-cpu falls with it:
1.33×, 1.10×, 1.06×.

Beyond CRECK 114, then, faster chemistry gains little more in this flame.
The remaining gain is in transport and, after it, the solver's own work:

- **Cheaper transport in the Jacobian, on the CPU.** After the split, each
  Jacobian evaluates the rates (Ns+2)·Np times but the transport properties
  3·(Ns+2)·Np times, in the finite-difference groups. Each group recomputes
  the properties of every point, though it perturbs only a third of them.
- **Transport on the GPU** (roadmap, Phase 5).

## M2.4: split Jacobian

`@SplitJacobian true` builds every block-tridiagonal Jacobian of the YTM, YT
and Y (fixed T) stages in two parts:

- **Chemistry:** per internal point i and unknown j in (Y_1..Y_Ns, T), the
  rates at the base state and at the state with that unknown perturbed by the
  kernel's own step hJ_j. All in one call: `cusmoke_source_terms` with
  `@cuSMOKE`, else OpenSMOKE++'s kinetics state by state. The blocks
  `d(omega_k/rho)/dx_j` and `d(Q/(rho cp))/dx_j` use the rho and cp of the
  base state.
- **Everything else:** the kernel's usual groups of finite differences, with
  omega and Q frozen at the base state: kinetics skipped in `Properties()`.
  The variation of rho and cp is then in this part, through `1/rho` and
  `1/(rho cp)`. The two parts differ from plain finite differences only by
  the O(h) truncation of that product.

The hook is in OpenSMOKE++ (branch `cusmoke-flame` of `~/OpenSMOKEpp-cusmoke`):

- `source/math/SplitJacobianHook.h` detects at compile time a system with
  `SplitJacobian()`, `ChemistryJacobianBegin/Column/End`.
- The NLS and DAE `KernelTridiagonalBlock::NumericalJacobian` then compute
  every column's step first, call Begin, run the groups adding the column's
  chemistry, and call End.
- Systems without these functions compile to the same operations as before:
  `@SplitJacobian false` reproduces the reference byte for byte.
- The flame's three interfaces (NLS, DAE, false transient) forward to the
  flame. The false transient's residual is `y − y0 − dt f`, so its chemistry
  entries are scaled by −dt.

`@cuSMOKEResidual false` keeps the residual's rates on the CPU and uses the
GPU for the blocks only. The frozen rates are then the CPU's base rates, so
the transport differences cancel exactly against the residual.

**Checks.** `CUSMOKE_SPLIT_JACOBIAN_CHECK=1` (environment) builds the plain
Jacobian too and compares J·v for random v:
`max |J_split v − J_plain v| / max |J_plain v|`. On H2/CO, over 52 Jacobians:

| Variant | Median | Max |
|---|---|---|
| CPU split vs CPU plain | 5.8e-9 | 1.1e-5 |
| GPU split vs GPU plain | 6.0e-9 | 7.9e-6 |

GPU blocks against a CPU plain Jacobian (`@cuSMOKEResidual false`) give a
median of 1.4e-4. That is the noise floor of a finite-difference Jacobian:
each column divides rounding of order 1e-16 of the gross rates by a step that
can be as small as 1e-8, and two implementations round differently. It is
not an error of the split.

Every split run converges to the reference flame:

- same S_L to 10 digits;
- same grid;
- the same number of `Properties()` calls within 0.1%;
- profiles within 2e-10 of each species' peak (H2/CO, GRI), and within 2.5e-5
  for the trace HO2CHO on CRECK 114.
