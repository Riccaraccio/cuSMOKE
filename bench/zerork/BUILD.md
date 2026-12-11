# Building Zero-RK

## CPU, laptop (2026-11-20)

Zero-RK `master` at `672186f548886f4a364cbab414bf65608ae454ec` (2026-10-20),
cloned to `~/src/zero-rk`, built in `~/src/zero-rk-build-cpu`, installed to
`~/opt/zerork-cpu`. GCC 13.3, CMake 3.28, Open MPI 4.1 (`/usr/bin/mpicc`;
MPICH is installed too, so name the wrappers), OpenBLAS 0.3.26 for BLAS and
LAPACK, no MKL.

```bash
git clone --depth 1 https://github.com/LLNL/zero-rk.git ~/src/zero-rk
export CMAKE_BUILD_PARALLEL_LEVEL=2           # the dependencies, built at configure time
cmake -S ~/src/zero-rk -B ~/src/zero-rk-build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/zerork-cpu -DENABLE_MPI=ON \
  -DMPI_C_COMPILER=/usr/bin/mpicc -DMPI_CXX_COMPILER=/usr/bin/mpicxx
make -C ~/src/zero-rk-build-cpu -j2 && make -C ~/src/zero-rk-build-cpu install
ctest --test-dir ~/src/zero-rk-build-cpu -j2  # 145/145 passed
```

- Configure (2 min) downloads and builds SuperLU, SuperLU_DIST and
  **SUNDIALS 5** into the build tree: it does not touch
  `~/opt/sundials-7.9.0-cuda`.
- The libraries are shared (`libzerork_cfd_plugin.so`): executables need
  `LD_LIBRARY_PATH=$HOME/opt/zerork-cpu/lib` (the example scripts set it).
- **Fast exponential**: by default Zero-RK uses a platform fast `exp`
  (`ZERORK_EXP_LIBC=OFF`). That is what its users run, so the timings keep it;
  for the parity check against OpenSMOKE++ at rtol 1e-12, build a second
  install with `-DZERORK_EXP_LIBC=ON` if the agreement stalls above ~1e-10.

## Checks

1. Zero-RK's example `share/zerork/examples/cfd_plugin_tester/run.sh` (H2 and
   DME dense and sparse, n-heptane sparse; 32 reactors, constant volume,
   20 atm), run on a copy: the mechanism parsing logs match `outputs.ref`
   apart from date and paths; the histories match to 2.7e-5 (H2) and 3.3e-4
   (DME) relative, the largest differences at the print time on the ignition
   front (1833.09 K against 1833.07 K), a shift of the ignition time.
2. `bench/zerork/tester_example.sh ~/opt/zerork-cpu <out>` on cuSMOKE's own
   `tests/kinetics/{hydrogen,gri30}` CHEMKIN files: both parse (only the
   "cp(Tmax) greater than equipartition value" thermo warnings), every run
   exits 0, constant volume ends hotter than constant pressure, the 1000 K
   GRI reactors do not ignite in 1 ms, dense and sparse agree to the 6 digits
   of the history files. Laptop (WSL2, Release), development numbers, not
   benchmark ones:

   | Run | T end (K) | Solve, 10 calls (s) | Steps (sum of per-call means) |
   |---|---|---|---|
   | hydrogen, constant P, dense | 2690.6-2884.2 | 0.578 | 1208 |
   | hydrogen, constant P, sparse | 2690.6-2884.2 | 0.760 | 868 |
   | hydrogen, constant V, dense | 2905.6-3016.3 | 0.560 | 1107 |
   | hydrogen, constant V, sparse | 2905.6-3016.3 | 0.618 | 761 |
   | gri30, constant P, dense | 1000.0-2777.2 | 1.458 | 663 |
   | gri30, constant P, sparse | 1000.0-2777.2 | 2.289 | 648 |
   | gri30, constant V, dense | 1000.0-2929.4 | 1.468 | 687 |
   | gri30, constant V, sparse | 1000.0-2929.4 | 2.361 | 679 |

## What the first run taught

- **`preconditioner_threshold` is required** in the plugin's options file.
  Without it the plugin prints `Failed to parse options file, continuing with
  default options` and ignores *every* option in the file (tolerances, dense
  or sparse, `max_steps`): the run still succeeds. Grep the output for that
  line after every run (`tester_example.sh` does).
- Units are SI: `P` in Pa, `dpdt` in Pa/s, `e_src` in J/kg/s.
- The tester's compositions are mole fractions; it builds the mixture from
  `fuel_composition`, `oxidizer_composition` and `phi`.
- The tester forwards `constant_volume`, `stop_after_ignition` and
  `delta_temperature_ignition` to the plugin with
  `zerork_reactor_set_{int,double}_option`, under the options-file names
  (`zerork_cfd_plugin_tester.cpp:94`): the setters take those names.
- The tester can read reactor states from files (`state_files`,
  `state_files_cfd`): a possible shortcut to the `zerork_batch` driver.
- The plugin also defaults `sort_reactors 1`, `load_balance 1`,
  `abstol 1e-20`, `max_steps 5000`, `min_mass_fraction 1e-30`,
  `cvode_num_retries 3` (with a 0.1 atol adjustment per retry): set them all
  explicitly in the benchmark.

## CPU, cluster (bovisa3, 2026-11-20)

`bench/zerork/build_zerork_cluster.sh`, copied to and run from
`/global-scratch/flash_pool/rcaraccio/zerork/` on the login node (the home
directory's 10 GB quota is nearly full): source in `src/` (same commit),
build in `build-cpu/`, install in `cpu/`. The login node reaches GitHub, so
configure downloads SuperLU, SuperLU_DIST and SUNDIALS 5 itself.

- gcc 13.2 (the default gcc is 4.8.5); Open MPI 4.1.8 (built with gcc 12.5)
  with `OMPI_CC/CXX/FC` pointing its wrappers at gcc 13.2 (the default
  `mpicc` is Open MPI 1.10 with gcc 4.8.2).
- cmake 3.31.4 (`cmake-3.31.0-gcc-14.2.0`): the conda cmake is 4.4, which
  refuses the bundled googletest. It is built with gcc 14 and needs its
  `libstdc++` (`CXXABI_1.3.15`), and the Makefiles call cmake throughout, so
  `LD_LIBRARY_PATH` starts with `gcc-14.2.0/lib64`; gcc 14's `libstdc++` runs
  gcc 13's code, so **run Zero-RK with the same `LD_LIBRARY_PATH`** (gcc 14
  lib64, gcc 13 lib64, Open MPI 4.1.8 lib).
- **MKL 2025.3** (`MKLROOT`): Zero-RK links it statically and sequentially for
  BLAS/LAPACK and uses MKL's vector `exp` (`ZERORK_HAVE_MKL=ON`), where the
  laptop build has OpenBLAS and fmath. OpenSMOKE++ uses MKL too. MKL is known
  to take slower paths on AMD processors (the A30 node is an EPYC 9684X): the
  same for both codes, but say so with the numbers.
- No `-march`: binaries built on the login node (Xeon Gold 6242R) run on the
  compute nodes.
- 145/145 of Zero-RK's tests pass; its `cfd_plugin_tester` example (31 s on
  the login node) matches `outputs.ref` as on the laptop: 2.7e-5 (H2),
  3.3e-4 (DME), 1.03e-4 (n-heptane) relative, the last at the ignition front.
- `cluster_env.sh` holds this environment (source it to build or run by hand;
  gcc 13.2 itself needs the ISL and MPFR libraries on `LD_LIBRARY_PATH`).
- The `zerork_batch` driver: `bench/zerork/{CMakeLists.txt,zerork_batch.cpp}`
  and `tests/batch_dataset.h` copied to `zerork/tools/` (the cuSMOKE checkout
  on the cluster is left alone), built in `zerork/tools/build/`.
- OpenSMOKE++'s BatchReactor (the cluster's `~/OpenSMOKEppSolvers` is an
  older tree without a CMake build): the laptop's `~/OpenSMOKEpp` and
  `~/OpenSMOKEppSolvers` sources copied (`rsync -C`) to
  `flash_pool/rcaraccio/opensmoke/`, built by `build_opensmoke_cluster.sh`
  (Release `-O3`, MKL 2025.3 static as on the laptop, Boost 1.85, Eigen 3.4,
  libconfig++ 1.7.3; `-DBLAS_DIR=$MKLROOT` is needed, or `mkl.h` is not found).
  Its MKL is the OpenMP-threaded one (`mkl_gnu_thread`): run it with
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` next to other processes. It needs a
  `license.dat` next to the binary: a symbolic link to the user's existing
  one (`bulk_pool/rcaraccio/fiber-1D/solver-build/OpenSMOKEppSolvers/build/`).
- The cluster job: `sge_osm_vs_zrk.sh` (RESULTS.md), states generated on the
  laptop (`make_reference ... sweep --dt 1e-12`, only `y0` is used) and copied
  to `zerork/states/`.
- Not built there: the parity build (parity was settled on the laptop).

## Two more CPU builds, for the parity check (2026-11-20)

Same source commit, same configure line as above plus `-DZERORK_EXP_LIBC=ON`:

| Prefix | Source | Purpose |
|---|---|---|
| `~/opt/zerork-cpu` | stock | timings (Zero-RK as its users run it) |
| `~/opt/zerork-cpu-libcexp` | stock, libc `exp` | shows the fast `exp` is not what differs |
| `~/opt/zerork-cpu-osmconst` | `make_parity_source.py` copy, libc `exp` | parity with OpenSMOKE++ |

```bash
rsync -a --exclude .git ~/src/zero-rk/ ~/src/zero-rk-osmconst/
python3 bench/zerork/make_parity_source.py ~/src/zero-rk-osmconst
cmake -S ~/src/zero-rk-osmconst -B ~/src/zero-rk-build-osmconst ... -DZERORK_EXP_LIBC=ON \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/zerork-cpu-osmconst
```

The parity build reads the **original** CHEMKIN files: it converts calories
itself, so `match_opensmoke_calorie.py`'s output would scale the activation
energies twice. Each prefix needs its own `zerork_batch` build
(`-DZERORK_ROOT=...`): the driver finds the library by its RPATH.

What it showed (GRI 3.0, 200 states, constant volume, rtol 1e-12, atol 1e-14;
`opensmoke_vs_zerork.sh --rtols ""`), Zero-RK sparse against OpenSMOKE++ with
the analytic Jacobian:

| Zero-RK | end T, median | end T, largest | largest dY per state, median | largest dY |
|---|---|---|---|---|
| stock, original CHEMKIN | 1.5e-4 K | 15.4 K | 3.0e-8 | 2.1e-3 |
| stock, `match_opensmoke_calorie.py` CHEMKIN | 9.5e-6 K | 1.1 K | 1.8e-9 | 1.5e-4 |
| libc `exp`, same CHEMKIN | 9.5e-6 K | 1.1 K | 1.8e-9 | 1.5e-4 |
| parity build, original CHEMKIN | 1.9e-9 K | 2.3e-6 K | 3.5e-13 | 3.1e-10 |

The largest differences are always on the states that ignite at the end of
`dt` (T0 about 1507-1510 K), where a shift of the ignition time is amplified.
With OpenSMOKE++'s constants the two codes agree to the tolerance of the tight
runs: same kinetics, same thermodynamics, and Zero-RK's fast `exp` changes
nothing visible.

## GPU

`build_zerork_gpu.sh <src> <build> <prefix> <arch> [jobs]` (same source commit
as the CPU builds): `-DENABLE_GPU=ON`, MAGMA on (its default with the GPU), MPI
on. Zero-RK's configure downloads and builds **MAGMA 2.10** (from
icl.utk.edu, every precision: the long part) and **SUNDIALS 5.8** with CUDA and
MAGMA dense, both as external projects that do not receive
`CMAKE_CUDA_COMPILER`; the script puts CUDA 12.6 first on `PATH` and in
`CUDACXX`/`CUDAToolkit_ROOT`, or they would find another `nvcc` (the laptop's
Ubuntu CUDA 12.0 in `/usr/bin`).

Also needed: `-DCCCL_DIR=$CUDA/lib64/cmake/cccl` (the GPU plugin links
`CCCL::CCCL` after a bare `find_package(CCCL)`, which does not find CUDA 12.6's
config by itself: the generate step fails after the whole MAGMA build). The
installed prefix has two plugins, `libzerork_cfd_plugin.so` (CPU only: it
ignores `gpu`) and `libzerork_cfd_plugin_gpu.so`; `bench/zerork/CMakeLists.txt`
links the GPU one when it is there and prints which.

### Laptop (sm_75, 2026-11-23)

`~/src/zero-rk-build-gpu`, installed to `~/opt/zerork-gpu`. Configure, with
MAGMA and SUNDIALS 5.8 built inside it, 63 min at `-j2`; Zero-RK itself 7 min.
145/145 of its tests pass (all CPU ones).

- **Zero-RK's default GPU solver crashes.** `dense 0, iterative 1` (SPGMR,
  sparse preconditioner factored by cuSolverRf) segfaults in
  `cusolverRfBatchAnalyze` (`cusolver_rf_manager::factor`, at the first
  preconditioner setup), in `zerork_batch` and in Zero-RK's own
  `examples/cfd_plugin_tester/run_gpu.sh` ("Sparse GPU", H2), whose dense CPU,
  sparse CPU and dense GPU runs succeed. Its inputs are host copies, as the
  Host API wants; the fault is a host read of an address near 0x5_0000_0000.
  WSL2, CUDA 12.6 (cuSolverRf is deprecated since CUDA 12), driver 576.88:
  not WSL: it crashes the same way on the A30 (native Linux, driver
  565.57.01, CUDA 12.6; job 665603, 2026-11-23). Not tried: a build against
  an older CUDA (the cluster has 11.2 and 12.2).
- MAGMA paths work: `--solver dense` (batched dense LU) and `dense-pc`, every
  reactor on the GPU (timing log). On 200 GRI ignition states, rtol 1e-7
  (laptop, development numbers): dense with analytic J 6.3 s, with
  finite-difference J (the choice of Zero-RK's GPU example) 12.6 s, dense-pc
  10.4 s; so `Zd` uses the analytic J.
- `zerork_gpu_bench.sh` ran on GRI ignition, N = 100 and 300, rtol factors 1
  and 0.1, with the GPU build: Z, Zw and the sparse sweep fail (above) and are
  logged as FAILED, everything else completes; a dense sweep (groups of 32 and
  128) works.

```bash
bash bench/zerork/build_zerork_gpu.sh ~/src/zero-rk ~/src/zero-rk-build-gpu ~/opt/zerork-gpu 75 2
cmake -S bench/zerork -B build-zerork-gpu -DZERORK_ROOT=$HOME/opt/zerork-gpu -DMPI_CXX_COMPILER=/usr/bin/mpicxx
cmake --build build-zerork-gpu
```

What the GPU path does (`applications/cfd_plugin`, read 2026-11-23), and what
`zerork_batch` sets because of it:

- `zerork_reactor_manager.cpp` `SolveReactors`: on a rank with a GPU, the
  sorted reactors are cut into groups of at most `n_reactors_max` (the last
  two halved when fewer than `2 n_reactors_max` remain); one `CvodeSolver` per
  group, over all its reactors (option B). A group smaller than
  `n_reactors_min` (options-file default **256**) is solved **on the CPU**,
  reactor by reactor, inside the same rank: `zerork_batch --group-min`
  defaults to 1 (GPU only), and the driver warns when the timing log shows
  CPU solves in a `--gpu 1` run.
- Sorting (`sort_reactors`, default 1) orders the reactors by their cost in
  the previous call (`ZERORK_FIELD_COST`, the steps; on the GPU every reactor
  of a group gets the group's steps). With no history (all costs 1) it does
  nothing. `zerork_batch` owns the cost array: `--warm 0` resets it before
  every solve, `--warm 1` runs one untimed solve and then sorts every solve by
  the one before (a CFD run after its first step). If the plugin owns it, it
  keeps the previous call's costs whenever the reactor count is unchanged
  (`rc_default_.resize`), so repeated solves would silently become warm.
- Linear algebra on the GPU (`solver_cvode.cpp`, `reactor_nvector_serial_cuda.cu`):
  `dense 0, iterative 1` (default) SPGMR with the factored sparse
  preconditioner; `dense 1, iterative 1` SPGMR with a MAGMA-factored dense
  preconditioner (`--solver dense-pc`); `dense 1, iterative 0` CVODE direct with
  MAGMA's batched dense LU (`SUNMatrix_MagmaDenseBlock`, `--solver dense`),
  the analytic J densified on the device (`--analytic 1`) or difference
  quotients (`--analytic 0`).
- `always_solve_temperature` (default 1) is written explicitly: with 0, the
  plugin freezes T of reactors whose T rose less than 2 K in the previous call.

### Cluster (bovisa3, A30 = sm_80)

Built 2026-11-23 on the login node: `$R/build-gpu`, installed to `$R/gpu`;
configure (MAGMA, SUNDIALS 5) 31 min, total 36 min at `-j4`; MKL found
(`ZERORK_HAVE_MKL ON`, so MAGMA's LAPACK question is settled); 145/145 tests
pass. The driver is in `$R/tools/build-gpu` (links `libzerork_cfd_plugin_gpu.so`
and CUDA 12.6's runtime). Not run on the A30 yet: whether the sparse GPU path
crashes there as on the laptop is the first thing the job shows (Z rows
FAILED, or not). How it was deployed and built, with
R=/global-scratch/flash_pool/rcaraccio/zerork (the login node reaches GitHub
and icl.utk.edu; compute nodes may not):

```bash
# laptop: copy this folder and the dataset header, keeping the layout CMakeLists.txt expects
rsync -a bench/zerork/ bovisa3:$R/tools/bench/zerork/
rsync -a tests/batch_dataset.h bovisa3:$R/tools/tests/
# bovisa3, login node (MAGMA takes hours: nohup, ssh -x)
cd $R && ZERORK_CLUSTER=1 nohup bash tools/bench/zerork/build_zerork_gpu.sh $R/src $R/build-gpu $R/gpu 80 4 > build-gpu.out 2>&1 &
source tools/bench/zerork/cluster_env.sh
$CMAKE -S tools/bench/zerork -B tools/build-gpu -DZERORK_ROOT=$R/gpu -DMPI_CXX_COMPILER=$OMPI/bin/mpicxx
$CMAKE --build tools/build-gpu
# then, from $R/tools:  qsub bench/zerork/sge_zrk_gpu.sh  (and qsub -v MODE=accuracy ...)
```


## Pair 3 tools

- `zerork_batch --gpu 1` (options above), per-state steps in the output
  dataset, the plugin's timing log summarized after the run.
- `zerork_gpu_bench.sh <cusmoke-build> <zerork_batch> --pools DIR`: C, A and
  Zero-RK (Z cold, Zw warm, Zd MAGMA dense) on the first N states of the M3.8
  pools (`dataset_head.py` cuts them, nothing integrated), the
  `n_reactors_max` sweep, `--rtol-factors` for error against time, accuracy
  of each code against a tight run of its own model, the two tight runs
  against each other (`model.csv`). `analyze_gpu.py <out>` prints the table.
- `sge_zrk_gpu.sh`: the A30 job, `MODE=curve` (speedup-curve sizes) or
  `MODE=accuracy` (one N per mechanism, rtol factors 1, 0.1, 0.01).

Laptop smoke test of the plumbing (2026-11-23, CPU-only Zero-RK, so Z on the
CPU and flagged by the driver's warning; H2/CO ignition, N = 100 and 300):
every method, the sweep, both tight runs and the summary run end to end.
Two things it showed, which shape the comparison:

- At the same nominal rtol (1e-7) Zero-RK is less accurate than C and A
  against its own tight run: median 8.6 tolerance units against 1.1 (C) and
  0.2 (A); the largest errors on states igniting at the end of `dt`, on H, O
  and OH. Hence `--rtol-factors`: compare error against time, not time at
  equal rtol.
- The two models differ a lot on ignition states: end T median 66 K, largest
  261 K over 100 H2/CO ignition states (`dt` 1e-5 s), from the frozen `rho` and
  `cp` over `dt` of cuSMOKE's chemistry step and Zero-RK's three constants
  (RESULTS.md). So each code is measured against its own tight run.
