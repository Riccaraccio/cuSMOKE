# Premixed flame 1D with GPU chemistry

OpenSMOKE++'s `PremixedLaminarFlame1D` with its chemistry on the GPU through
cuSMOKE's C API. The flame keeps its grid and Newton/DAE solvers on the CPU.
cuSMOKE supplies:

- the rates of every grid point, in one batch per residual call;
- the chemistry part of the block-tridiagonal Jacobian, in one batch per
  Jacobian (the split Jacobian, below);
- optionally the transport properties (`docs/flame-transport.md`).

Not to be confused with `docs/flames.md`, which replays laminar-flame dumps of
Basilisk as batch-reactor datasets.

**Result (A30, chemistry on the GPU):** on CRECK 114, 1.85× faster than
OpenSMOKE++ v0.23.0 as it is, with the same converged flame. Of that, 1.39×
comes from the split Jacobian on the CPU alone; against that split CPU
baseline the GPU gives 1.33×, the whole Amdahl ceiling. On CRECK 621 the run
is 1.39× faster than v0.23.0, of which 1.33× is the split on the CPU; the GPU
adds 1.05× against a ceiling of 1.06×. Transport grows like Ns² and takes 71%
of the run there, so chemistry's share, and the GPU's ceiling, fall as the
mechanism grows. Transport in the Jacobians and on the GPU:
`docs/flame-transport.md`.

## Where the code is

| What | Where |
|---|---|
| Flame solver with the hook | `~/OpenSMOKEppSolvers-cusmoke`, branch `cusmoke-flame` from tag `v0.23.0` of OpenSMOKEppSolvers; later branches `transport-reuse`, `gpu-transport`, `gpu-lu` in `~/OpenSMOKEppSolvers-transport` |
| Jacobian hook | `~/OpenSMOKEpp-cusmoke`, branch `cusmoke-flame` from tag `v0.23.0` of OpenSMOKE++ (`source/math/SplitJacobianHook.h`, the two `KernelTridiagonalBlock.hpp`) |
| C API entry points | `cusmoke_source_terms`, `cusmoke_transport_properties` (`include/cusmoke/cusmoke.h`), ctests `capi_sources_<mech>`, `transport_<mech>` |
| Cases | `bench/flame/<mech>/input.dic`: FlameSpeed, fuel/air, φ = 1, 300 K, 1 atm, cuSMOKE's own preprocessed mechanisms; CRECK 621 is n-heptane at 298 K with radiation and Polimi soot (OpenSMOKE++'s tutorial 08a); `c2h4_rich_621` a rich sooting ethylene flame |
| Tools | `bench/flame/run_flame.sh` (one run), `timing_pass.sh` (configurations in sequence), `sge_flame_timing.sh` (the same on the A30), `compare_flames.py` (S_L, profiles and soot against a reference), `summarize.py` (timers table) |

Why v0.23.0: v0.24's flame includes `MOM/MOM.hpp`, a soot method-of-moments
library that is not public. The flame changes from v0.23 to v0.24 are all
soot models, and v0.23.0 matches the OpenSMOKE++ that cuSMOKE is validated
against.

### Building

The flame needs CEQ (`~/CEQ/build/ceq.a`), libgfortran after it on the link
line, and MKL (on the laptop `/opt/intel/oneapi/mkl/2026.2`; the 2025.3
install has libraries but no headers). The branch fixes v0.23.0's CMake: it
builds the `blocktdsge` Fortran library (`dgeblttrf/s`), adds MKL's include
path, and corrects a typo in `test/BatchReactor_test.cmake`.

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
flame's one translation unit takes about 2.6 GB of RAM. On the cluster the
flame is built with MKL 2025.3 and linked `--as-needed`, since the compute
nodes have no `libconfig++`.

### Dictionary keys (PremixedLaminarFlame1D)

| Key | Meaning |
|---|---|
| `@cuSMOKE true` | rates and heat release on the GPU (`cusmoke_source_terms`), one call per `Properties()` |
| `@cuSMOKEKernel warp\|thread` | warp per point (default) or thread per point |
| `@cuSMOKECheck N` | every N calls, compare with OpenSMOKE++'s rates (and transport) (not timed) |
| `@cuSMOKEResidual false` | the residual's rates on the CPU, the GPU for the Jacobian blocks only |
| `@SplitJacobian true` | chemistry part of the Jacobian from one batch of perturbed states (GPU with `@cuSMOKE`, else CPU) |
| `@SplitJacobianTransport none\|points\|temperature` | transport reuse in split Jacobians (`docs/flame-transport.md`) |
| `@cuSMOKETransport true` | transport properties on the GPU (`docs/flame-transport.md`) |

`@KineticsModifier` is refused together with `@cuSMOKE`: the GPU reads the
mechanism from `kinetics.xml` and cannot apply a modifier. `Properties()`
always times its parts (thermo, transport, kinetics and, with cuSMOKE, the
GPU's host, copy and kernel times); the timers are printed at the end.

## Rates on the GPU

`Properties()` loops over the points for thermo and transport as before.
Instead of each point's kinetics it makes one `cusmoke_source_terms` call after
the loop: states `(Y, T)` per point and `P` in, `MW_k wdot_k` into `omega_` and
`Q·(1 − heat loss)` into `Q_` out. The call passes `rho = cp = 1` to the
reactor RHS, so its output is `MW_k wdot_k` and `Q` themselves; this is exact
because the rates take their concentrations from P, T and Y only, as
`c_tot x_k`, the flame's own formula. The call queues the copies and the
kernel on the default stream and synchronizes once.

**Agreement.** ctest `capi_sources_<mech>` compares the GPU rates with
OpenSMOKE++'s on flame-like states (unnormalized Y, a few slightly negative
traces), in units of the gross rates: both kernels within 1.3e-13 for every
mechanism, H2/CO to CRECK 621. Inside the flame, `@cuSMOKECheck 20` gives
2.4e-12 (H2/CO) and 4.6e-10 (GRI) on omega, scaled by each species' peak, and
3.3e-14 and 1.9e-14 on Q. The only points excluded are those outside the rates'
documented bounds (T clamped to [200, 5000] K, Y_k > 1 taken as 1).

## Split Jacobian

One block-tridiagonal Jacobian by finite differences is 3·(Ns+2) residual
calls, each evaluating the rates at every point, while a group's perturbation
changes the chemistry of only a third of the points. `@SplitJacobian true`
builds every Jacobian of the YTM, YT and Y (fixed T) stages in two parts:

- **Chemistry:** per internal point i and unknown j in (Y_1..Y_Ns, T), the
  rates at the base state and at the state with that unknown perturbed by the
  kernel's own step hJ_j: (Ns+2)·(Np−2) states in one call
  (`cusmoke_source_terms` with `@cuSMOKE`, else OpenSMOKE++'s kinetics state
  by state). The blocks `d(omega_k/rho)/dx_j` and `d(Q/(rho cp))/dx_j` use the
  rho and cp of the base state.
- **Everything else:** the kernel's usual groups of finite differences, with
  omega and Q frozen at the base state. The variation of rho and cp is then in
  this part, through `1/rho` and `1/(rho cp)`. The two parts differ from plain
  finite differences only by the O(h) truncation of that product.

The hook is in OpenSMOKE++ (branch `cusmoke-flame` of `~/OpenSMOKEpp-cusmoke`):
`source/math/SplitJacobianHook.h` detects at compile time a system with
`SplitJacobian()`, `ChemistryJacobianBegin/Column/End`; the NLS and DAE
`KernelTridiagonalBlock::NumericalJacobian` then compute every column's step
first, call Begin, run the groups adding the column's chemistry, and call End.
Systems without these functions compile to the same operations as before:
`@SplitJacobian false` reproduces the reference byte for byte. The false
transient's residual is `y − y0 − dt f`, so its chemistry entries are scaled
by −dt.

**Checks.** `CUSMOKE_SPLIT_JACOBIAN_CHECK=1` (environment) builds the plain
Jacobian too and compares J·v for random v,
`max |J_split v − J_plain v| / max |J_plain v|`. On H2/CO, over 52 Jacobians:
median 5.8e-9, max 1.1e-5 (CPU split against CPU plain); 6.0e-9 and 7.9e-6
(GPU against GPU). GPU blocks against a CPU plain Jacobian give a median of
1.4e-4, the noise floor of a finite-difference Jacobian whose two
implementations round differently.

## Same flame

CPU reference flames (pristine v0.23.0, serial, Release, MKL; laptop, CRECK
368 and 621 on the A30):

| Mechanism | Species / reactions | S_L [cm/s] | Grid points |
|---|---|---|---|
| H2/CO (`hydrogen`) | 21 / 62 | 212.126028 | 142 |
| GRI 3.0 | 53 / 325 | 37.503943 | 218 |
| CRECK C1–C3 HT | 114 / 1999 | 37.066942 | 253 |
| CRECK TOT HT | 368 / 14462 | 37.05029343 | 255 |
| CRECK TOT HT LT SOOT NOX (n-heptane) | 621 / 27829 | 40.42210261 | 337 |

With `@cuSMOKE false` the hooked binary writes a `Solution.final.out` identical
byte for byte to the pristine one. Every GPU and split configuration converges
to the same flame on the laptop and on the A30: S_L to 10 digits, the same
grid, T within 1e-9 K, profiles within 2e-10 of each species' peak (H2/CO,
GRI). On the larger mechanisms the largest scaled differences are in traces
whose peak mass fraction is 5e-13 or less (HO2CHO on CRECK 114: 3e-5); no
species differs by more than 6e-13 in absolute terms, and split-cpu differs
from cpu as much as the GPU runs do.

**Soot.** The 621 tutorial flame is stoichiometric and forms no soot (soot
mass fraction peak 5.3e-17, volume fraction 2.7e-20, peaking in the cold gas):
its soot output cannot compare CPU and GPU. A comparison of soot needs a
flame that soots (`bench/flame/c2h4_rich_621`, φ = 2.34). `compare_flames.py`
compares `Solution.soot.out` and the particle size distribution whenever both
runs have them.

## Timings on the A30

`bench/flame/sge_flame_timing.sh`, A30 and EPYC 9684X, Release, serial CPU,
one slot. The nodes ran other users' CPU jobs throughout: on CRECK 114 and
smaller the load was steady (transport, the same CPU work in every run, varied
by 4%), on CRECK 368 it was not (50%), so its wall-time ratios are not
significant; on CRECK 621 they hold to about 10%. Configurations:

- `cpu`: OpenSMOKE++ v0.23.0 as it is;
- `gpu-warp`, `gpu-thread`: rates of each residual call on the GPU;
- `split-cpu`: the split Jacobian on the CPU, **the fair CPU baseline** for any
  GPU claim;
- `split-gpu`: the split Jacobian and the residual's rates on the GPU;
- `split-gpujac`: GPU for the Jacobian blocks only.

Times in seconds, summed over the run. Properties is the whole of
`Properties()` (thermo + transport + kinetics); Kinetics is the rates of the
residual (the CPU loop, or the whole GPU call); Blocks is the chemistry part
of the split Jacobians.

| Mechanism | Run | Wall | Properties | Transport | Kinetics | of which GPU kernel | Blocks |
|---|---|---|---|---|---|---|---|
| H2/CO | cpu | 4.6 | 2.32 | 0.93 | 1.26 | | |
| | split-cpu | 4.6 | 2.02 | 1.00 | 0.87 | | 0.11 |
| | split-gpu | 4.7 | 1.79 | 0.87 | 0.79 | 0.42 | 0.03 |
| GRI | cpu | 47.4 | 30.69 | 15.25 | 14.76 | | |
| | gpu-warp | 35.9 | 19.43 | 15.20 | 3.55 | 1.71 | |
| | split-cpu | 39.6 | 21.94 | 15.19 | 6.06 | | 1.56 |
| | split-gpu | 35.0 | 17.75 | 15.48 | 1.56 | 0.75 | 0.38 |
| CRECK 114 | cpu | 535.3 | 407.18 | 161.08 | 242.35 | | |
| | gpu-warp | 298.2 | 176.95 | 155.33 | 18.61 | 12.03 | |
| | gpu-thread | 435.4 | 312.61 | 155.81 | 153.77 | 147.32 | |
| | split-cpu | 384.2 | 218.58 | 159.15 | 56.11 | | 38.78 |
| | split-gpu | 288.7 | 163.96 | 156.15 | 4.62 | 2.99 | 2.42 |
| | split-gpujac | 341.9 | 215.61 | 156.28 | 55.95 | | 2.96 |
| CRECK 368 | cpu | 14788 | 11590 | 7031 | 4509 | | |
| | gpu-warp | 7217 | 5062 | 4778 | 251.0 | 229.7 | |
| | split-cpu | 7572 | 4959 | 4694 | 230.1 | | 482.6 |
| | split-gpu | 8848 | 6196 | 6126 | 23.4 | 19.1 | 26.1 |
| CRECK 621 | cpu | 63148 | 49634 | 34932 | 14540 | | |
| | gpu-warp | 44966 | 32814 | 31467 | 1208.7 | 993.4 | |
| | split-cpu | 47447 | 32780 | 32014 | 614.1 | | 2153.5 |
| | split-gpu | 45276 | 32559 | 32345 | 61.1 | 51.0 | 179.3 |

Speedups over `cpu` (wall). The ceiling is split-cpu's wall time over the same
run without its chemistry (kinetics + blocks):

| Mechanism | split-cpu (no GPU) | gpu-warp | split-gpu | split-gpu over split-cpu | Ceiling over split-cpu |
|---|---|---|---|---|---|
| H2/CO | 0.98× | | 0.98× | 1.00× | |
| GRI | 1.20× | 1.32× | **1.35×** | 1.13× | |
| CRECK 114 | 1.39× | 1.80× | **1.85×** | **1.33×** | 1.33× |
| CRECK 368 | 1.95× | 2.05× | 1.67× | 0.86× (load) | 1.10× |
| CRECK 621 | 1.33× | 1.40× | 1.39× | 1.05× | 1.06× |

1. **The rates are nearly free on the GPU.** On CRECK 114 the rates of the
   whole run go from 242 s (CPU) to 18.6 s with one GPU call per residual
   (13×), and with the split from 95 s (split-cpu) to 7.0 s (split-gpu). A
   residual call costs 0.57 ms (0.37 kernel, 0.15 copies) against the CPU's
   7.4 ms for the same ~112 points; a CRECK 621 call (152 points) 5.9 ms of
   kernel and 0.9 ms of copies.
2. **The GPU reaches its Amdahl ceiling against split-cpu.** What is left is
   not chemistry: of split-gpu's 289 s on CRECK 114, transport is 156 s (54%),
   the rest outside `Properties()` (diffusion fluxes, derivatives, the block LU,
   the DAE/NLS bookkeeping) 122 s (42%), all chemistry 7 s (2.4%). On CRECK
   621: transport 71%, the rest 28%, chemistry 0.5%.
3. **With chemistry on the GPU the split hardly matters** (gpu-warp and
   split-gpu within 3% on CRECK 114): the split is what the *CPU* needs.
4. **Small mechanisms do not gain.** On H2/CO every configuration is within
   about 10%; a call holds 50–150 points, so per-call latency dominates. On the
   laptop's GPU (FP64 at 1:32) GPU rates per residual lose up to GRI and win
   only from CRECK 114.

Cost per point of the `cpu` runs, in µs (ranges for CRECK 368 and 621 because
of the load):

| Mechanism | Kinetics | Transport | Kinetics ÷ transport |
|---|---|---|---|
| H2/CO | 2.4 | 1.8 | 1.4 |
| GRI | 9.3 | 9.6 | 1.0 |
| CRECK 114 | 66 | 44 | 1.5 |
| CRECK 368 | 421 | 439–657 | 0.64–0.96 |
| CRECK 621 | 564 | 1242–1355 | 0.42–0.45 |

Transport per point grows like Ns² (from CRECK 114, 10–15× at 368 species and
28–31× at 621, against 10.4× and 29.7× for Ns²); kinetics grows more slowly
than the number of reactions. Chemistry's share of a split-cpu run falls from
25% (CRECK 114) to 9.4% (368) and 5.8% (621), and the GPU's ceiling with it.
Beyond CRECK 114 the gain is in transport and the solver's own work:
`docs/flame-transport.md`.
