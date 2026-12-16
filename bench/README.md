# Benchmarks

How to run each benchmark. Results and their discussion are in `docs/`
(`speedup.md`, `integrator-choice.md`, `profiling.md`, `flames.md`,
`batchreactor.md`, `premixed-flame.md`); raw data goes to `bench/results/`
(git-ignored).

| Script | Measures | Results |
|---|---|---|
| `run_bench.sh`, `bench_kinetics` | formation rates, GPU vs OpenSMOKE++ | `docs/profiling.md` |
| `run_ode_bench.sh` | options A and C vs CPU CVODE, fixed batch sizes | `docs/integrator-choice.md` |
| `speedup_bench.sh`, `core_scaling.sh`, `sge_equal_cost.sh` | speedup against N, cores the GPU is worth | `docs/speedup.md` |
| `opensmoke_calibration.sh` | the CPU baseline against OpenSMOKE++'s BatchReactor | below |
| `analytic_sweep.sh` | accuracy against an exact solution | `docs/analytic.md` |
| `ignition_map.sh` | ignition-delay maps, GPU vs OpenSMOKE++ | `docs/batchreactor.md` |
| `flames/` | laminar-flame snapshots as batches | `docs/flames.md` |
| `flame/` | the premixed flame 1D with GPU chemistry | `docs/premixed-flame.md` |
| `zerork/` | comparison with Zero-RK | `zerork/README.md` |

`sge_*.sh` run them as SGE jobs on the cluster's A30.

## Kinetics benchmark

`bench_kinetics` times `formation_rates` against OpenSMOKE++ on the CPU (serial
and OpenMP) for one mechanism over a range of batch sizes. Method and options
are in the header of `bench_kinetics.cpp`.

| Column | Meaning |
|---|---|
| `kernel ms` | `formation_rates` alone, states already on the GPU (cudaEvent, median) |
| `e2e ms` | upload + `formation_rates` + download, including the AoS/SoA repacking: what a solver pays per call |
| `CPU1`, `CPUT st/s` | OpenSMOKE++ states/s with 1 and T OpenMP threads |
| `x kernel`, `x e2e` | GPU states/s over CPU-T states/s |
| `diff` | GPU vs CPU `wdot` on the same states, relative to the state's largest \|wdot\| |

```bash
cmake --build build -j
bench/run_bench.sh build            # all preprocessed mechanisms -> bench/results/*.csv
./build/bench_kinetics tests/kinetics/gri30/kinetics-compiled --n 64,4096   # one mechanism
```

Plots (matplotlib, pandas): `python3 bench/plot_bench.py [results.csv] [--vs other.csv]`
writes kernel time, throughput (reactions/s), share of time outside the kernel,
speedup and GPU-equivalent CPU cores to `bench/results/plots_<csv name>/`;
`--vs` adds this GPU over another run's GPU. Default: the newest CSV.

The two large CRECK mechanisms need their preprocessed folder (not in git):
```bash
cd tests/kinetics/creck2003_tot_ht_368 && \
  ~/OpenSMOKEppSolvers/build/OpenSMOKEpp_CHEMKIN_PreProcessor.sh --input input.dic
```

Caveats:

- OpenSMOKE++ is compiled without MKL unless CMake gets
  `-DCUSMOKE_OPENSMOKE_MKL=ON -DMKL_ROOT=...`; then its rate constants use MKL's
  vectorized `exp`, as production builds do. The `build` column says which
  (`Release` or `Release+MKL`); say which one a speedup is against.
- For large N the CPU runs only its first `n_cpu` states (about
  `--cpu-budget` seconds per measurement): its cost per state does not depend
  on N. The CSV records `cpu1_n` and `cpuT_n`.
- The kernel time includes `formation_rates`' host-side work (occupancy queries
  in `block_size_for`, launch).
- Laptop CPUs boost and throttle with temperature: repeat a run, and compare
  medians, before reading much into a 10% difference.

## Batch-reactor integration benchmark

`bench/run_ode_bench.sh [build-dir] [--mech ...] [--batches ...] [--n "200 1000"] [--cpu1 1] [--spgmr 1] [--nonnegative 1] [--rosw 1]`
integrates the test batches of `make_reference` over `dt` = 1e-5 s on the same
RHS at the same tolerances on both sides (rtol 1e-7, atol 1e-12 on Y, 1e-6 K
on T), by default both without the `Y >= 0` constraint (`--nonnegative 1`:
both with):

| Column | Meaning |
|---|---|
| `cpu_cvode` | `make_reference`: serial CVODE per state (dense, difference-quotient Jacobian), OpenMP over states; the integration loop only |
| `cpu_cvode_nonneg` | the same with `Y >= 0`, which makes CPU CVODE faster: the CPU's best setup (default runs only) |
| `gpu_lu` | option A, `cvode_batch` with the direct sparse LU; wall time including CVODE setup and transfers |
| `gpu_spgmr` | option A with SPGMR (`--spgmr 1`; slow, see `docs/cvode_batch.md`) |
| `gpu_rosw` | option C, `rosw_batch` (`test_rosw_batch --twin 0`), never constrained; wall time including device allocations and transfers. `steps` holds the accepted steps of the slowest state (`--rosw 0`: skipped) |
| `max_err_vs_cpu` | GPU end states against the CPU's, in tolerance units: an agreement check between two runs at the same loose tolerance, not an accuracy measure |

- The script exports `CUDA_MODULE_LOADING=EAGER` (unless set): CUDA loads every
  module when the context is created, before the timed region. With lazy
  loading a GPU wall includes 15 to 186 ms of module loading on the A30
  (`docs/profiling.md`), which matters for runs of a few tenths of a second.
- It passes option C's Jacobian age itself (`--rosw-age`, default 1), although
  `rosw_batch`'s own default is 20.
- The datasets it builds stay in `bench/results/ode_data_<stamp>/`. At these
  tolerances `make_reference`'s element-drift check (1e-10, meant for the tight
  reference) can fail (up to 6.7e-10 measured): the script accepts that.
- Plots (`bench/plot_ode_bench.py`, matplotlib, pandas) go to
  `bench/results/plots_<csv name>/`, one panel per batch and one line per
  mechanism: `speedup.png`, `time.png`, `step_time.png` (GPU time per batch
  step) and `steps.png` (batch steps of option A).
  `python3 bench/plot_ode_bench.py a.csv b.csv` merges several runs;
  `--gpu-rerun` replaces the GPU column with a GPU-only rerun (`ode_gpu_*.csv`).
- CRECK 368 and 621 are expensive on the CPU side: `make_reference` took
  0.37-0.40 s per ignition or burning state on 8 laptop threads for CRECK 368
  and 1.3-1.7 s for CRECK 621, so 4000 states are 25 min to 2 h per batch.
  On the GPU, option A needs about 1.1 MB per state for CRECK 368 and 2.1 MB
  for CRECK 621 (CVODE's matrix and its copy of `J`, the entry-major `J`, the
  LU factors): at most about 3000 and 1800 states on 4 GB, 20,000 and 11,000 on
  an A30's 24 GB.
- On the cluster, `bench/sge_ode_bench.sh` runs it as an SGE job (build with
  SUNDIALS first, `docs/sundials.md`). Without options: H2/CO, GRI 3.0 and
  CRECK 114 at 1000, 4000 and 16,000 states, CPU on the job's 16 slots.
  `qsub -v CUSMOKE_NCU=1` adds the Nsight Compute time budget per kernel on
  GRI ignition 16,000 (`bench/ncu_budget.py`); the node may restrict GPU
  counters to administrators (`ERR_NVGPUCTRPERM`), and the job then keeps the
  bench results only.
- GPU times on node-c-2 scatter by up to 2× from run to run with nothing else
  on the GPU: compare runs through the minimum of several repetitions
  (`--gpu-reps`).

## Speedup curve

`bench/speedup_bench.sh` (on the A30: `qsub bench/sge_speedup.sh`) measures
the GPU against the CPU as a function of the number of states N, per
mechanism and batch, together with the accuracy of every run:

- **One pool per mechanism and batch.** `make_reference <mech> <batch> --n
  Nmax` at the working tolerances (rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K, no
  `Y >= 0` constraint) builds and integrates Nmax states; its integration loop
  is the CPU time at Nmax. The batches are shuffled, so every smaller N is the
  pool's first N states (`make_reference --from pool --n N`, which also gives
  the CPU time at N). A Fatehi replay half is a pool of its cells, shuffled
  first (`--shuffle 1`): they come in the grid's order.
- **Times.** CPU: the integration loop of `make_reference` on 16 threads
  (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`). GPU: the wall time of
  `test_rosw_batch` (option C, `--twin 0`) and `test_cvode_batch` (option A),
  setup and transfers included, `CUDA_MODULE_LOADING=EAGER`. A GPU run under
  20 s is repeated up to three times and the fastest kept.
- **Accuracy.** A tight reference of the pool's first M states
  (`make_reference --from pool --n M` at its defaults, rtol 1e-12), and
  every run's first min(M, N) states against it in units of the working
  tolerances (`compare_batch --states --csv`). Per-state integrators (the CPU,
  option C) give the same error at every N; option A's depends on the batch.
- **Plots.** `bench/plot_speedup.py <run-dir>`: one figure per batch
  (`<b>` = ignition, burning, mixed, fatehi), N on a log axis:
  `speedup_<b>.png` (option C and option A side by side, one line per
  mechanism), `time_<b>.png` and `worst_<b>.png` (wall time and largest error
  against N, one panel per mechanism, CPU, C and A as three lines),
  `accuracy_<b>.png` (violins per mechanism), and `breakeven.csv` (the N
  where the speedup crosses 1).
  `bench/worst_states.sh <build> <run-dir>` reruns the three methods on the
  tight references' states (copied to `<run-dir>/tight/`) and keeps their end
  states; `bench/plot_worst_states.py <run-dir>` then draws
  `worst_states_<b>_<mech>.png` (the error of each component of the worst
  states, one figure per workload) and `worst_states.csv`.

**Core- and cost-equivalent speedup.** `bench/core_scaling.sh` (job
`bench/sge_core_scaling.sh`, the whole A30 node) integrates the pools of a
speedup run on p = 192 down to 1 cores, one thread per core, socket by
socket; `bench/plot_core_scaling.py <scaling-run> <speedup-run>` gives the
cores the GPU is worth and the speedup against the cores of the same price
(`--cpu-price`, `--gpu-price`, `--cpu-cores`). `bench/sge_equal_cost.sh`
reruns the CPU side of a speedup run on the cores of the A30's price (30,
one socket reserved) at every N, and `plot_speedup.py --cpu-times
<equalcost>/scaling.csv` draws the curves against that baseline, the one
`docs/speedup.md` uses.

## Is the CPU baseline fair?

`bench/opensmoke_calibration.sh` runs the same states through `make_reference`
and through OpenSMOKE++'s own BatchReactor parametric analysis
(OpenSMOKEppSolvers `src/batchreactor/BatchReactor.cpp`, the `@OdeSolver
OpenSMOKE` BDF, constant pressure): a stoichiometric CH4/air mixture at T0
evenly spaced from 1000 to 1600 K, 1 atm, dt 1e-3 s, rtol 1e-7 (OpenSMOKE++
has one atol, 1e-12), one thread each. OpenSMOKE++'s time is its process time
minus that of a 2-point run (start-up). Laptop (i7-1065G7), `make_reference`
Release:

| Mechanism | States | make_reference | OpenSMOKE++ | OpenSMOKE++ / make_reference | Igniting states |
|---|---|---|---|---|---|
| GRI 3.0 | 1000 | 4.84 ms per state | 5.15 ms | 1.06 | 139 and 141 |
| CRECK 114 | 300 | 35.7 ms | 30.4 ms | 0.85 | 22 and 23 |

The baseline costs what OpenSMOKE++'s own tool costs, within 15%. The end
temperatures agree to a median of 3e-6 K (GRI) and 6e-5 K (CRECK 114). The
largest differences, 523 and 568 K, are states that ignite at the end of dt,
where the physics differ: `make_reference` freezes rho and cp over dt (the
chemistry step of a CFD code), OpenSMOKE++ updates them.

## Analytic integrator test

`bench/analytic_sweep.sh` runs the CPU, option C and option A on the toy
mechanism `tests/kinetics/analytic` at rtol 1e-3 to 1e-10 and compares every
state with its exact end state; `bench/plot_analytic.py` draws
`convergence.png`, `violins.png`, `work.png` and `runaway.png`. Method and
results: `docs/analytic.md`.

## Ignition-delay map

`bench/ignition_map.sh <build> [--mech gri30 --fuel CH4 --phis "0.5 1 2"
--pressures "1 10 40" --T-min 1100 --T-max 1700 --n 13 --end-time 0.5
--rtol 1e-7 --atol 1e-12 --dT-max 5]` runs a fuel/air map at constant
pressure twice: through `cusmoke_batchreactor` on the GPU as one input
(`@EquivalenceRatios`, `@Pressures`), and through OpenSMOKE++'s
`OpenSMOKEpp_BatchReactor.sh` as one input per (phi, P) (`--opensmoke none`
skips it). It writes `log.txt` with both wall times.
`bench/plot_ignition_map.py <out>` writes `compare.csv` (every delay from both
tools), `summary.txt` (largest and median difference per criterion, and every
case above 1%) and `ignition_map.png`. Results: `docs/batchreactor.md`.

## Running on the cluster (A30)

1. **Dependencies on the node:** CUDA 12.x and CMake >= 3.24, a GCC with
   OpenMP, Boost (filesystem, regex), Eigen3, and the OpenSMOKE++ source tree
   (header-only here; copy `~/OpenSMOKEpp/source`). The preprocessed mechanism
   folders are plain files, so copy them instead of preprocessing there (the
   preprocessor needs a license; reading `kinetics.xml` does not).
   Problems met on the chimica2 cluster:
   - System CMake too old (3.16): `conda install -c conda-forge "cmake>=3.24"`
     or `pip install --user cmake`. Configuring with an old CMake leaves a broken
     `build/`: delete it before reconfiguring.
   - `cc1plus: ... libisl.so.23: cannot open shared object file`: gcc 13 needs
     its own libraries on the path. Run `set-gcc-13.2` in every shell that
     builds or runs (and in job scripts).
   - `nvcc warning : incompatible redefinition for option 'compiler-bindir'`:
     a conda CUDA env sets `NVCC_PREPEND_FLAGS=-ccbin=<conda c++>`; CMake's
     `-ccbin` comes later and wins. `unset NVCC_PREPEND_FLAGS` before building.
   - `git pull` fails (`could not read Username for 'https://github.com'`):
     the cluster has no GitHub credentials. Bring the commits from the laptop
     as a bundle (`<cluster-head>` = `git log -1` on the cluster):
     ```bash
     git bundle create cusmoke.bundle <cluster-head>..main      # laptop
     scp cusmoke.bundle <cluster>:<checkout>/..
     git pull --ff-only ../cusmoke.bundle main                  # cluster
     ```
   - `ctest: ... libssl.so.10: cannot open shared object file` on a compute
     node: there `PATH` finds the system CMake 3.16, not the conda one that
     configured the build. Call the build's own `ctest` (`CMAKE_CTEST_COMMAND`
     in `build/CMakeCache.txt`) by its full path.
   - The A30 nodes refuse GPU performance counters: use Nsight Systems, not
     Nsight Compute.
2. **Build for both GPUs:**
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CUDA_ARCHITECTURES="75;80" -DOpenSMOKEpp_ROOT=/path/to/OpenSMOKEpp
   cmake --build build -j
   ctest --test-dir build      # validate on that GPU before timing it
   ```
   The tests need a GPU, so on a login node without one run them as a job:
   ```bash
   qsub -N cusmoke_ctest -b y -S /bin/bash -cwd -j y -o bench/results/ctest_\$JOB_ID.out \
        -l h_rt=00:15:00 -q acch2.q -l "h=node-c-1|node-c-2" -pe smp 1 \
        "bash -ic \"set-gcc-13.2; <conda env>/bin/ctest --test-dir build --output-on-failure\""
   ```
3. **Run on a whole node or a fixed number of slots** (the CPU columns use
   every core the job has; a shared node makes them meaningless). Check queue,
   host and PE name in the `sge_*.sh` script, then
   `mkdir -p bench/results && qsub bench/sge_<name>.sh`. The jobs do not build:
   they time whatever is in `build/`, so rebuild after every update of the
   checkout. Compare against serial CPU numbers or say how many threads the
   CPU had.
