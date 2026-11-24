# Kinetics benchmark

`bench_kinetics` times the GPU kernel `formation_rates` against OpenSMOKE++ on
the CPU (serial and OpenMP) for one mechanism over a range of batch sizes.
It is the first baseline for M1.7: the kernel is validated
(`test_kineticsload`) but not optimized. Method and options are in the header
of `bench_kinetics.cpp`.

| Column | Meaning |
|---|---|
| `kernel ms` | `formation_rates` alone, states already on the GPU (cudaEvent, median) |
| `e2e ms` | upload + `formation_rates` + download, including the AoS/SoA repacking: what a solver pays per call |
| `CPU1`, `CPUT st/s` | OpenSMOKE++ states/s with 1 and T OpenMP threads |
| `x kernel`, `x e2e` | GPU states/s over CPU-T states/s |
| `diff` | GPU vs CPU `wdot` on the same states, relative to the state's largest \|wdot\| |

## Run on this machine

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

## Run on the cluster (A30)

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
3. **Run on a whole node** (the CPU columns use every core the job has; a
   shared node makes them meaningless):
   ```bash
   export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
   bench/run_bench.sh build
   ```
   With SGE on part of a shared node: check queue, host and PE name in
   `bench/sge_bench.sh`, then `mkdir -p bench/results && qsub bench/sge_bench.sh`.
   The job does not build: it times whatever `build/bench_kinetics` is there,
   so rebuild (step 2) after every update of the checkout.
   Compare against CPU1 (serial, does not depend on the slots) or say how many
   threads CPU-T had.
4. Copy `bench/results/bench_<host>_<date>.csv` and `.log` back.

## Caveats

- OpenSMOKE++ is compiled without MKL unless CMake gets
  `-DCUSMOKE_OPENSMOKE_MKL=ON -DMKL_ROOT=...`; then its rate constants use MKL's
  vectorized `exp`, as production builds do. The `build` column says which
  (`Release` or `Release+MKL`); say which one a speedup is against.
- For large N the CPU runs only its first `n_cpu` states (about
  `--cpu-budget` seconds per measurement): its cost per state does not depend
  on N. The CSV records `cpu1_n` and `cpuT_n`.
- The kernel time includes `formation_rates`' host-side work (occupancy queries
  in `block_size_for`, launch). How much of the small-N time that is has not
  been measured yet.
- Results from before 2026-10-26 used the occupancy API's block size alone
  (768 threads on sm_75), which left SMs idle; see `docs/profiling.md`.
  Rerun before comparing against them.
- Laptop CPUs boost and throttle with temperature: repeat a run, and compare
  medians, before reading much into a 10% difference.

# Batch-reactor integration benchmark (GPU vs CPU)

`bench/run_ode_bench.sh [build-dir] [--mech ...] [--batches ...] [--n "200 1000"] [--cpu1 1] [--spgmr 1] [--nonnegative 1] [--rosw 1]`
integrates the M3.2 test batches over `dt` = 1e-5 s on the same RHS at the
same tolerances on both sides (rtol 1e-7, atol 1e-12 on Y, 1e-6 K on T), by
default both without the `Y >= 0` constraint (`--nonnegative 1`: both with):

| Column | Meaning |
|---|---|
| `cpu_cvode` | `make_reference`: serial CVODE per state (dense, difference-quotient Jacobian), OpenMP over states; the integration loop only |
| `cpu_cvode_nonneg` | the same with `Y >= 0`, which makes CPU CVODE faster: the CPU's best setup (default runs only) |
| `gpu_lu` | option A, `cvode_batch` with the direct sparse LU; wall time including CVODE setup and transfers |
| `gpu_spgmr` | option A with SPGMR (`--spgmr 1`; slow, see `docs/cvode_batch.md`) |
| `gpu_rosw` | option C, `rosw_batch` (`test_rosw_batch --twin 0`): a Rosenbrock-W integrator per state, never constrained; wall time including device allocations and transfers. `steps` holds the accepted steps of the slowest state, the longest chain one thread runs (`--rosw 0`: skipped; since 2026-11-13) |
| `max_err_vs_cpu` | GPU end states against the CPU's, in tolerance units: an agreement check between two runs at the same loose tolerance, not an accuracy measure |

Since 2026-11-19 the script exports `CUDA_MODULE_LOADING=EAGER` (unless set):
CUDA loads every module when the context is created, before the timed region,
instead of at a kernel's first use inside it. Earlier GPU walls include 15 to
186 ms of lazy loading per run on the A30 ("Nsight Systems on the A30" below;
about 12 ms on H2/CO cold on the laptop), which matters only for runs of a
few tenths of a second. Since the same day the `gpu_lu` rows use option A's
fused setup (`docs/cvode_batch.md`, "Fused setup"). The `gpu_rosw` rows are
unchanged: the script passes option C's Jacobian age itself (`--rosw-age`,
default 1), although `rosw_batch`'s own default is now 20
(`docs/integrator-choice.md`).

The datasets it builds stay in `bench/results/ode_data_<stamp>/`. At these
tolerances `make_reference`'s element-drift check (1e-10, meant for the
tight reference) can fail (up to 6.7e-10 measured): the script accepts that.

At the end it draws its plots with `bench/plot_ode_bench.py` (matplotlib,
pandas) into `bench/results/plots_<csv name>/`, one panel per batch and one
line per mechanism: `speedup.png` (best CPU time ÷ GPU time), `time.png`,
`step_time.png` (GPU time per batch step) and `steps.png` (batch steps of
option A). `python3 bench/plot_ode_bench.py a.csv b.csv` merges several runs;
`--gpu-rerun` replaces the GPU column with a GPU-only rerun
(`ode_gpu_*.csv`), as for `plots_ode_laptop_20261105/`.

All five mechanisms run (`--mech`), but CRECK 368 and 621 are expensive on
the CPU side: `make_reference` (dense LU, difference-quotient Jacobian) took
0.37-0.40 s per ignition or burning state on 8 laptop threads for CRECK 368
and 1.3-1.7 s for CRECK 621 (16 states each, 2026-11-05), so 4000 states are
25 min to 2 h per batch and CPU setup, before the GPU. Building the batch
itself takes 20-110 s. On the GPU, option A needs about 1.1 MB per state for
CRECK 368 and 2.1 MB for CRECK 621 (CVODE's matrix and its copy of `J`, the
entry-major `J`, the LU factors; arithmetic from nnz(J) = 32,453 and 58,350,
nnz(L+U) = 37,286 and 70,887): at most about 3000 and 1800 states on the
laptop's 4 GB, 20,000 and 11,000 on an A30's 24 GB. With 16 states the
laptop GPU took 77-120 s (CRECK 368) and 167-269 s (CRECK 621) per batch,
against 6-27 s on the CPU: with one thread per state, 16 states leave the GPU
idle.

On the cluster, `bench/sge_ode_bench.sh` runs it as an SGE job (same
environment and preflight as `sge_bench.sh`; build with SUNDIALS first,
`docs/sundials.md`). Without options: H2/CO, GRI 3.0 and CRECK 114 at 1000,
4000 and 16,000 states, CPU on the job's 16 slots. `qsub -v CUSMOKE_NCU=1`
adds the Nsight Compute time budget per kernel on GRI ignition 16,000
(`bench/ncu_budget.py`, as in `docs/profiling.md`, "Option A kernels"). The
node may restrict GPU counters to administrators (`ERR_NVGPUCTRPERM`): the
job then reports it and keeps the bench results.

## Results (2026-11-04)

GTX 1650 Ti Max-Q (CUDA 12.6, driver 576.88, Release) against an i7-1065G7
(4 cores, 8 threads), WSL2. RHS without a lower bound on `Y`. CSV:
`bench/results/ode_LAPTOP-Rcaraccio_20261104-2000.csv` (unconstrained). The
CPU column with `Y >= 0` was timed afterwards on the same states
(`make_reference --from`, 8 threads), because the constraint makes CPU
CVODE faster while the GPU LU does not need it: the last column compares
each side in its best setup.

| Mechanism | Batch | n | CPU 8 thr, `Y >= 0` | CPU 8 thr | CPU 1 thr | GPU LU (steps) | GPU LU / best CPU |
|---|---|---|---|---|---|---|---|
| H2/CO | cold | 200 | 0.009 s | 0.016 s | 0.014 s | 0.033 s (4) | 3.7 |
| H2/CO | cold | 1000 | 0.020 s | 0.034 s | 0.068 s | 0.042 s (4) | 2.1 |
| H2/CO | ignition | 200 | 0.273 s | 0.512 s | 1.21 s | 4.97 s (1,643) | 18 |
| H2/CO | ignition | 1000 | 1.23 s | 1.85 s | 4.59 s | 6.75 s (2,219) | 5.5 |
| H2/CO | burning | 200 | 0.094 s | 0.115 s | 0.312 s | 1.41 s (432) | 15 |
| H2/CO | burning | 1000 | 0.519 s | 0.695 s | 1.73 s | 1.67 s (535) | 3.2 |
| H2/CO | mixed | 200 | 0.014 s | 0.017 s | 0.023 s | 2.11 s (661) | 150 |
| H2/CO | mixed | 1000 | 0.034 s | 0.046 s | 0.098 s | 2.54 s (882) | 75 |
| GRI 3.0 | cold | 200 | 0.035 s | 0.035 s | 0.116 s | 0.070 s (3) | 2.0 |
| GRI 3.0 | cold | 1000 | 0.157 s | 0.181 s | 0.517 s | 0.118 s (3) | 0.75 |
| GRI 3.0 | ignition | 200 | 0.334 s | 0.486 s | 1.08 s | 9.95 s (1,539) | 30 |
| GRI 3.0 | ignition | 1000 | 1.51 s | 1.85 s | 4.50 s | 12.4 s (1,620) | 8.2 |
| GRI 3.0 | burning | 200 | 0.561 s | 0.596 s | 1.98 s | 9.57 s (1,492) | 17 |
| GRI 3.0 | burning | 1000 | 2.87 s | 3.51 s | 7.59 s | 16.0 s (2,070) | 5.6 |
| GRI 3.0 | mixed | 200 | 0.033 s | 0.040 s | 0.110 s | 0.287 s (49) | 8.7 |
| GRI 3.0 | mixed | 1000 | 0.191 s | 0.197 s | 0.481 s | 0.988 s (128) | 5.2 |

What it shows:

- **No GPU run stalled** (16 of 16); the earlier run on the clipped RHS
  with the constraint stalled on 2 of 16
  (`ode_LAPTOP-Rcaraccio_20261104-1813.csv`, `docs/cvode_batch.md`).
- **The CPU (8 threads, constrained) wins every batch with chemistry**, by
  3.2x (H2/CO burning 1000) to 150x (H2/CO mixed 200). The GPU wins only
  GRI cold 1000, where nothing happens in 3 steps (0.118 s against 0.157 s).
- **Option A takes far more steps than any single state needs.** One CVODE
  advances the batch with one step size and one error norm, so every state
  takes the steps of the stiffest one: 1,620 batch steps on GRI ignition
  1000, where the CPU needs a median of 56 per state (max 561, constrained),
  and 2,219 on H2/CO ignition 1000 against a median of 424 (max 689). Each
  batch step also costs several milliseconds of launches and
  synchronizations, nearly independent of n (GRI ignition: 6.5 ms per step
  at n = 200, 7.6 ms at n = 1000).
- **The GPU time grows slowly with n, the CPU time linearly**, from 200 to
  1000 states: GPU LU on GRI ignition 9.95 to 12.4 s, CPU 0.33 to 1.51 s. The
  ratio falls from 30 to 8.2 and from 18 to 5.5 on H2/CO ignition. Larger
  batches were not run; the batch's step count also grows with n (H2/CO
  ignition: 1,643 to 2,219).
- **Mixed batches are the worst case for option A**: 99% of the states
  are cold and need 3 steps, but all of them take the 661-882 steps of the
  1% that ignite.

This is the measurement behind the plan's option C (M3.6): a per-state
integrator, with each state's own step size, inside one kernel.

## Larger batches and CRECK 114 (2026-11-05)

Same machine and setup. H2/CO and GRI at 4000 and 16,000 states
(`ode_LAPTOP-Rcaraccio_20261104-2051.csv`), CRECK 114 at 1000 and 4000
(`ode_LAPTOP-Rcaraccio_20261105-1024.csv`), CPU on 8 threads only. "GPU /
best CPU" divides the GPU time by the faster of the two CPU setups (below 1:
the GPU is faster).

| Mechanism | Batch | n | CPU | CPU `Y >= 0` | GPU LU (steps) | GPU / best CPU |
|---|---|---|---|---|---|---|
| H2/CO | cold | 4000 | 0.097 s | 0.107 s | 0.117 s (4) | 1.2 |
| H2/CO | cold | 16000 | 0.669 s | 0.723 s | 0.448 s (4) | 0.67 |
| H2/CO | ignition | 4000 | 6.94 s | 4.74 s | 12.7 s (2,365) | 2.7 |
| H2/CO | ignition | 16000 | 25.1 s | 17.8 s | 48.9 s (2,094) | 2.75 |
| H2/CO | burning | 4000 | 2.88 s | 4.29 s | 7.02 s (638) | 2.4 |
| H2/CO | burning | 16000 | 24.1 s | 16.8 s | 18.9 s (541) | 1.13 |
| H2/CO | mixed | 4000 | 0.533 s | 0.372 s | 5.99 s (760) | 16 |
| H2/CO | mixed | 16000 | 1.15 s | 1.03 s | 36.8 s (1,308) | 36 |
| GRI 3.0 | cold | 4000 | 1.55 s | 1.38 s | 0.403 s (3) | 0.29 |
| GRI 3.0 | cold | 16000 | 3.80 s | 2.96 s | 2.76 s (3) | 0.93 |
| GRI 3.0 | ignition | 4000 | 6.77 s | 5.99 s | 36.5 s (1,631) | 6.1 |
| GRI 3.0 | ignition | 16000 | 31.5 s | 24.4 s | 240 s (1,531) | 9.8 |
| GRI 3.0 | burning | 4000 | 14.0 s | 14.1 s | 52.1 s (2,054) | 3.7 |
| GRI 3.0 | burning | 16000 | 39.3 s | 41.8 s | 257 s (1,734) | 6.6 |
| GRI 3.0 | mixed | 4000 | 1.00 s | 1.28 s | 14.3 s (517) | 14 |
| GRI 3.0 | mixed | 16000 | 3.55 s | 3.03 s | 170 s (995) | 56 |
| CRECK 114 | cold | 1000 | 2.46 s | 2.39 s | 0.399 s (3) | 0.17 |
| CRECK 114 | cold | 4000 | 9.98 s | 10.2 s | 1.79 s (3) | 0.18 |
| CRECK 114 | ignition | 1000 | 14.3 s | 14.8 s | 50.4 s (1,959) | 3.5 |
| CRECK 114 | ignition | 4000 | 50.5 s | 40.4 s | 191 s (2,082) | 4.7 |
| CRECK 114 | burning | 1000 | 22.4 s | 22.5 s | 72.0 s (2,792) | 3.2 |
| CRECK 114 | burning | 4000 | 93.6 s | 68.5 s | 276 s (2,970) | 4.0 |
| CRECK 114 | mixed | 1000 | 2.35 s | 2.59 s | 7.48 s (271) | 3.2 |
| CRECK 114 | mixed | 4000 | 11.7 s | 9.84 s | 60.5 s (654) | 6.2 |

During the GPU runs `nvidia-smi` reads 97-100% utilization (GRI ignition
16,000: 749 MiB, 35 W, SM clock 1,575-1,755 MHz at the Max-Q power limit).
Under WSL2, Windows Task Manager shows this work under the NVIDIA GPU's
"Cuda" or "Compute" engine, not under "3D".

What it shows:

- **Option A does not cross over on any batch with chemistry.** The
  closest is H2/CO burning at 16,000 states (1.13). The GPU wins only the
  cold batches, where the states take 3-4 steps and the CPU's per-state
  cost is its setup (CRECK 114 cold: 2.4 ms per state on the CPU, 0.4 ms
  on the GPU).
- **Larger batches help until the GPU is full, not beyond.** The GPU time
  per batch step stops being flat: H2/CO ignition 5.4 ms at 4000 states,
  23 ms at 16,000 (linear in n, the ratio stays at 2.7); GRI ignition 7.6 ms
  at 1000, 22 ms at 4000, 157 ms at 16,000 (7x for 4x the states, so the
  ratio worsens from 6.1 to 9.8). The CPU stays linear.
- **Mixed batches get worse with n:** more states that ignite, and every
  cold state takes their steps (GRI mixed: 517 batch steps at 4000, 995 at
  16,000).
- **The larger mechanism is relatively better for the GPU** (CRECK 114:
  3.2-4.7, GRI: 3.7-9.8 at comparable n), but `make_reference` (dense LU,
  difference-quotient Jacobian) is a weak CPU baseline at that size: the
  plan's baseline for large mechanisms is OpenSMOKE++'s batch reactor sweep.

The worse-than-linear GRI scaling was the state-major LU factors: Nsight
Compute (`docs/profiling.md`, "Option A kernels") found `lu_factor_kernel`
and `lu_solve_kernel` 2.4-2.7 times slower per state at 16,000 than at 4000
states, from L1 thrashing, while `batch_rhs` and `batch_jacobian` stayed
flat. The factors are entry-major since then (next section); the table above
is the state-major LU.

## Entry-major LU factors (2026-11-05)

The same datasets after the factors `a` became entry-major
(`docs/layout.md`, "LU factors of option A"), GPU only
(`ode_gpu_LAPTOP-Rcaraccio_20261105-1152.csv`, a `test_cvode_batch` run per
dataset with the bench's arguments). "Before" is the GPU column of the table
above, "best CPU" its faster CPU setup (8 threads, not rerun).

| Mechanism | Batch | n | Best CPU | GPU before | GPU after (steps) | Speedup | GPU / best CPU, before | after |
|---|---|---|---|---|---|---|---|---|
| H2/CO | cold | 4,000 | 0.097 s | 0.117 s | 0.06 s (4) | 2.0x | 1.2 | 0.62 |
| H2/CO | cold | 16,000 | 0.669 s | 0.448 s | 0.19 s (4) | 2.4x | 0.67 | 0.28 |
| H2/CO | ignition | 4,000 | 4.74 s | 12.7 s | 8.09 s (2,296) | 1.6x | 2.7 | 1.7 |
| H2/CO | ignition | 16,000 | 17.8 s | 48.9 s | 26.3 s (2,231) | 1.9x | 2.8 | 1.5 |
| H2/CO | burning | 4,000 | 2.88 s | 7.02 s | 2.43 s (628) | 2.9x | 2.4 | 0.85 |
| H2/CO | burning | 16,000 | 16.8 s | 18.9 s | 6.56 s (498) | 2.9x | 1.1 | 0.39 |
| H2/CO | mixed | 4,000 | 0.372 s | 5.99 s | 3.56 s (819) | 1.7x | 16 | 9.6 |
| H2/CO | mixed | 16,000 | 1.03 s | 36.8 s | 13.7 s (1,149) | 2.7x | 36 | 13 |
| GRI 3.0 | cold | 4,000 | 1.38 s | 0.403 s | 0.185 s (3) | 2.2x | 0.29 | 0.13 |
| GRI 3.0 | cold | 16,000 | 2.96 s | 2.76 s | 0.778 s (3) | 3.5x | 0.93 | 0.26 |
| GRI 3.0 | ignition | 4,000 | 5.99 s | 36.5 s | 19.4 s (1,459) | 1.9x | 6.1 | 3.2 |
| GRI 3.0 | ignition | 16,000 | 24.4 s | 240 s | 86.7 s (1,553) | 2.8x | 9.8 | 3.6 |
| GRI 3.0 | burning | 4,000 | 14 s | 52.1 s | 26.2 s (1,965) | 2.0x | 3.7 | 1.9 |
| GRI 3.0 | burning | 16,000 | 39.3 s | 257 s | 114 s (2,094) | 2.3x | 6.6 | 2.9 |
| GRI 3.0 | mixed | 4,000 | 1 s | 14.3 s | 7.84 s (517) | 1.8x | 14 | 7.8 |
| GRI 3.0 | mixed | 16,000 | 3.03 s | 170 s | 53.3 s (838) | 3.2x | 56 | 18 |
| CRECK 114 | cold | 1,000 | 2.39 s | 0.399 s | 0.304 s (3) | 1.3x | 0.17 | 0.13 |
| CRECK 114 | cold | 4,000 | 9.98 s | 1.79 s | 0.813 s (3) | 2.2x | 0.18 | 0.08 |
| CRECK 114 | ignition | 1,000 | 14.3 s | 50.4 s | 51.3 s (2,111) | 1.0x | 3.5 | 3.6 |
| CRECK 114 | ignition | 4,000 | 40.4 s | 191 s | 96.5 s (1,941) | 2.0x | 4.7 | 2.4 |
| CRECK 114 | burning | 1,000 | 22.4 s | 72 s | 66.8 s (2,866) | 1.1x | 3.2 | 3.0 |
| CRECK 114 | burning | 4,000 | 68.5 s | 276 s | 145 s (2,894) | 1.9x | 4.0 | 2.1 |
| CRECK 114 | mixed | 1,000 | 2.35 s | 7.48 s | 6.96 s (271) | 1.1x | 3.2 | 3.0 |
| CRECK 114 | mixed | 4,000 | 9.84 s | 60.5 s | 32.6 s (597) | 1.9x | 6.2 | 3.3 |

The errors against the CPU end states are unchanged (same tolerance units to
two or three digits, e.g. GRI ignition 2.29e3).

What it shows:

- **H2/CO burning is the first batch with chemistry where the GPU wins:**
  0.85 of the CPU time at 4000 states, 0.39 at 16,000.
- **GRI ignition is now linear in n:** 13.3 ms per batch step at 4000,
  55.8 ms at 16,000 (4.2x; 22 and 157 ms before).
- **Small batches do not gain:** CRECK 114 at 1000 states 1.0-1.1x, because
  with 1000 threads the LU kernels have few warps per SM in either layout
  (`test_lu` at 1000 GRI states: factor 10.8 → 8.1 µs per state).
- **Step counts differ by up to 20% between runs** (GRI burning 16,000:
  1,734 before, 2,094 after; NVECTOR_CUDA's atomic reductions), so part of
  each speedup is the step count. Per step, GRI burning 16,000 went from
  148 to 54 ms.

## Entry-major Jacobian and batched LU updates (2026-11-05)

The same datasets after two more changes: `factor_lu` issues its updates in
batches of 4, and `jac` computes `J` entry-major and copies it into CVODE's
matrix (`docs/profiling.md`, "Option A kernels"). GPU only
(`ode_gpu_LAPTOP-Rcaraccio_20261105-1357.csv`); "entry-major LU" is the
previous section's run (`...-1152.csv`), best CPU as there.

| Mechanism | Batch | n | Best CPU | GPU 11-04/05 | Entry-major LU | Now (steps) | ms per step, entry-major LU → now | GPU / best CPU |
|---|---|---|---|---|---|---|---|---|
| H2/CO | cold | 4,000 | 0.097 s | 0.117 s | 0.06 s | 0.057 s (4) | 15.0 → 14.2 | 0.59 |
| H2/CO | cold | 16,000 | 0.669 s | 0.448 s | 0.19 s | 0.143 s (4) | 47.5 → 35.8 | 0.21 |
| H2/CO | ignition | 4,000 | 4.74 s | 12.7 s | 8.09 s | 11 s (2,397) | 3.5 → 4.6 | 2.3 |
| H2/CO | ignition | 16,000 | 17.8 s | 48.9 s | 26.3 s | 24.6 s (2,206) | 11.8 → 11.2 | 1.4 |
| H2/CO | burning | 4,000 | 2.88 s | 7.02 s | 2.43 s | 2.58 s (617) | 3.9 → 4.2 | 0.90 |
| H2/CO | burning | 16,000 | 16.8 s | 18.9 s | 6.56 s | 6.02 s (498) | 13.2 → 12.1 | 0.36 |
| H2/CO | mixed | 4,000 | 0.372 s | 5.99 s | 3.56 s | 2.97 s (805) | 4.3 → 3.7 | 8.0 |
| H2/CO | mixed | 16,000 | 1.03 s | 36.8 s | 13.7 s | 14.5 s (1,308) | 11.9 → 11.1 | 14 |
| GRI 3.0 | cold | 4,000 | 1.38 s | 0.403 s | 0.185 s | 0.136 s (3) | 61.7 → 45.3 | 0.10 |
| GRI 3.0 | cold | 16,000 | 2.96 s | 2.76 s | 0.778 s | 0.505 s (3) | 259 → 168 | 0.17 |
| GRI 3.0 | ignition | 4,000 | 5.99 s | 36.5 s | 19.4 s | 17.7 s (1,451) | 13.3 → 12.2 | 2.9 |
| GRI 3.0 | ignition | 16,000 | 24.4 s | 240 s | 86.7 s | 62.5 s (1,397) | 55.8 → 44.8 | 2.6 |
| GRI 3.0 | burning | 4,000 | 14 s | 52.1 s | 26.2 s | 23.5 s (1,959) | 13.3 → 12.0 | 1.7 |
| GRI 3.0 | burning | 16,000 | 39.3 s | 257 s | 114 s | 92.3 s (2,062) | 54.4 → 44.8 | 2.3 |
| GRI 3.0 | mixed | 4,000 | 1 s | 14.3 s | 7.84 s | 6.62 s (517) | 15.2 → 12.8 | 6.6 |
| GRI 3.0 | mixed | 16,000 | 3.03 s | 170 s | 53.3 s | 48.1 s (980) | 63.6 → 49.1 | 16 |
| CRECK 114 | cold | 1,000 | 2.39 s | 0.399 s | 0.304 s | 0.227 s (3) | 101 → 75.7 | 0.09 |
| CRECK 114 | cold | 4,000 | 9.98 s | 1.79 s | 0.813 s | 0.523 s (3) | 271 → 174 | 0.05 |
| CRECK 114 | ignition | 1,000 | 14.3 s | 50.4 s | 51.3 s | 47.2 s (2,176) | 24.3 → 21.7 | 3.3 |
| CRECK 114 | ignition | 4,000 | 40.4 s | 191 s | 96.5 s | 84.7 s (1,950) | 49.7 → 43.4 | 2.1 |
| CRECK 114 | burning | 1,000 | 22.4 s | 72 s | 66.8 s | 54.7 s (2,751) | 23.3 → 19.9 | 2.4 |
| CRECK 114 | burning | 4,000 | 68.5 s | 276 s | 145 s | 126 s (2,983) | 50.0 → 42.4 | 1.8 |
| CRECK 114 | mixed | 1,000 | 2.35 s | 7.48 s | 6.96 s | 5.95 s (271) | 25.7 → 22.0 | 2.5 |
| CRECK 114 | mixed | 4,000 | 9.84 s | 60.5 s | 32.6 s | 25.1 s (598) | 54.6 → 41.9 | 2.5 |

Errors against the CPU stay in the range of the previous runs (identical on
the cold batches; the mixed ones vary between runs as before, e.g. H2/CO
mixed 16,000 5.07e3 then 5.88e3).

What it shows:

- **GRI and CRECK 114 gain 8-23% per step** (most at 16,000 states and on
  the mixed batches), and their cold batches, where a Jacobian is a large
  part of 3 steps, 25-36%.
- **H2/CO does not change** beyond run-to-run spread (per step 3.5 → 4.6
  to 13.2 → 12.1 ms): its Jacobian was already cheap.
- **Still behind the CPU on most batches with chemistry**, by 1.4-3.3 on
  ignition and burning and 6.6-16 on the mixed ones, where one CVODE for
  the whole batch takes the steps of the stiffest state (options B and C).

## A30 against 16 EPYC threads (2026-11-05)

The same benchmark on the cluster (`bench/sge_ode_bench.sh`, commit 7b12252:
entry-major LU factors and Jacobian): NVIDIA A30 (24 GB, driver 565.57.01)
against an AMD EPYC 9684X on the job's 16 threads (`OMP_PROC_BIND=close`,
`OMP_PLACES=cores`), Release. Three jobs on node-c-2: H2/CO, GRI 3.0 and
CRECK 114 at 1000, 4000 and 16,000 states (`ode_node-c-2_20261105-1802.csv`);
CRECK 368 and 621 at 1000 and 4000 (`...-1826.csv`); CRECK 368 at 16,000
(`...-2030.csv`). The table has the largest batch of each mechanism; the CSVs
have the rest, and `plots_ode_node-c-2_20261105_all/` the plots of all three.
"GPU / best CPU" as above (below 1: the GPU is faster).

| Mechanism | Batch | n | CPU | CPU `Y >= 0` | GPU LU (steps) | GPU ms per step | GPU / best CPU |
|---|---|---|---|---|---|---|---|
| H2/CO | cold | 16,000 | 0.045 s | 0.046 s | 0.035 s (4) | 8.75 | 0.78 |
| H2/CO | ignition | 16,000 | 3.50 s | 2.64 s | 2.95 s (2,196) | 1.35 | 1.1 |
| H2/CO | burning | 16,000 | 1.38 s | 0.982 s | 0.805 s (555) | 1.45 | 0.82 |
| H2/CO | mixed | 16,000 | 0.077 s | 0.071 s | 1.63 s (1,245) | 1.31 | 23 |
| GRI 3.0 | cold | 16,000 | 0.311 s | 0.316 s | 0.107 s (3) | 35.7 | 0.34 |
| GRI 3.0 | ignition | 16,000 | 3.54 s | 3.55 s | 9.03 s (1,502) | 6.01 | 2.6 |
| GRI 3.0 | burning | 16,000 | 5.98 s | 6.02 s | 11.5 s (1,975) | 5.80 | 1.9 |
| GRI 3.0 | mixed | 16,000 | 0.338 s | 0.342 s | 6.07 s (943) | 6.43 | 18 |
| CRECK 114 | cold | 16,000 | 4.84 s | 4.85 s | 0.366 s (3) | 122 | 0.076 |
| CRECK 114 | ignition | 16,000 | 34.7 s | 33.2 s | 48.2 s (2,069) | 23.3 | 1.5 |
| CRECK 114 | burning | 16,000 | 55.8 s | 51.2 s | 71.8 s (2,991) | 24.0 | 1.4 |
| CRECK 114 | mixed | 16,000 | 5.11 s | 5.12 s | 31.8 s (1,323) | 24.1 | 6.2 |
| CRECK 368 | cold | 16,000 | 58.2 s | 58.1 s | 3.16 s (3) | 1,050 | 0.054 |
| CRECK 368 | ignition | 16,000 | 334 s | 301 s | 426 s (1,979) | 215 | 1.4 |
| CRECK 368 | burning | 16,000 | 538 s | 463 s | 595 s (2,858) | 208 | 1.3 |
| CRECK 368 | mixed | 16,000 | 60.4 s | 60.3 s | 286 s (1,219) | 235 | 4.7 |
| CRECK 621 | cold | 4,000 | 44.4 s | 44.4 s | 4.57 s (3) | 1,520 | 0.10 |
| CRECK 621 | ignition | 4,000 | 263 s | 235 s | 553 s (1,849) | 299 | 2.4 |
| CRECK 621 | burning | 4,000 | 422 s | 356 s | 800 s (2,562) | 312 | 2.2 |
| CRECK 621 | mixed | 4,000 | 47.8 s | 47.2 s | 162 s (512) | 316 | 3.4 |

GPU time per batch step on the ignition batches, in ms:

| Mechanism | n = 1000 | 4000 | 16,000 |
|---|---|---|---|
| H2/CO | 0.66 | 0.87 | 1.35 |
| GRI 3.0 | 3.33 | 3.95 | 6.01 |
| CRECK 114 | 14.8 | 17.2 | 23.3 |
| CRECK 368 | 137 | 136 | 215 |
| CRECK 621 | 282 | 299 | not run |

What it shows:

- **The same picture as on the laptop.** The GPU wins the cold batches
  (H2/CO at 16,000 states, GRI from 4000, every CRECK batch; CRECK 368 at
  16,000: 18x) and H2/CO burning at 16,000 (0.82). The other ignition and
  burning batches are 1.1 to 2.6 times slower than the CPU at the largest n,
  the mixed ones 3.4 to 23.
- **Both sides gained about the same over the laptop.** GRI ignition at
  16,000: the GPU went from 62.5 to 9.03 s, the best CPU from 24.4 to 3.54 s
  (6.9x each), so the ratio is 2.6 on both machines.
- **The A30 is not full at 16,000 states.** For 16 times the states a batch
  step costs 1.6 to 2.0 times more (second table), and from 4000 to 16,000
  1.4 to 1.6 times, where the laptop's step cost grew 2.4 (H2/CO) and 3.7
  times (GRI). The CPU stays linear, so larger batches would move the ratios
  towards the GPU; they were not run. The split of a step between kernels
  and launch or synchronization overhead was not measured there
  (`qsub -v CUSMOKE_NCU=1`).
- **The step count is what option A cannot fix.** GRI ignition at 16,000:
  1,502 batch steps, where serial CVODE takes a median of 56 and at most 595
  per state; CRECK 368: 1,979 against 45 and 943; H2/CO: 2,196 against 530
  and 812. Every state pays the batch's steps, which are also 2.1 to 2.7
  times the worst state's. A per-state integrator (option C, M3.6) takes
  each state's own.

## Option C on the laptop, H2/CO (2026-11-13)

First run with `gpu_rosw` (option C, `rosw_batch`, thread-per-state, commit
101433a): `bench/run_ode_bench.sh build --mech hydrogen --n "1000 4000 16000"
--cpu1 0`. GTX 1650 Ti Max-Q (CUDA 12.6, Release) against the i7-1065G7 on 8
threads, WSL2, one run per point. CSV and plots:
`bench/results/ode_LAPTOP-Rcaraccio_20261113-1155.csv`,
`plots_ode_LAPTOP-Rcaraccio_20261113-1155/`.

| Batch | n | Best CPU | GPU A (batch steps) | GPU C (slowest state's steps) | A / C |
|---|---|---|---|---|---|
| cold | 1000 | 0.028 s | 0.083 s (4) | 0.021 s (1) | 4.0 |
| cold | 4000 | 0.089 s | 0.066 s (4) | 0.026 s (1) | 2.5 |
| cold | 16000 | 0.497 s | 0.150 s (4) | 0.052 s (1) | 2.9 |
| ignition | 1000 | 1.23 s | 5.82 s (2,312) | 3.51 s (1,098) | 1.7 |
| ignition | 4000 | 6.58 s | 8.86 s (2,422) | 6.65 s (1,098) | 1.3 |
| ignition | 16000 | 20.8 s | **22.8 s** (2,202) | 27.5 s (1,098) | 0.83 |
| burning | 1000 | 0.554 s | 1.53 s (535) | 1.41 s (443) | 1.1 |
| burning | 4000 | 1.85 s | 2.40 s (618) | 2.39 s (443) | 1.0 |
| burning | 16000 | 8.42 s | **6.21 s** (569) | 9.18 s (443) | 0.68 |
| mixed | 1000 | 0.025 s | 1.93 s (881) | 2.69 s (1,000) | 0.72 |
| mixed | 4000 | 0.098 s | 2.86 s (818) | 3.28 s (975) | 0.87 |
| mixed | 16000 | 0.696 s | 12.5 s (1,199) | **6.10 s** (1,074) | 2.0 |

What it shows:

- **Option C beats option A while the GPU is not full** (up to 4000 states:
  ignition 1.3–1.7×, burning about even) and on the 16,000-state mixed batch
  (2.0×), where option A's single step size costs most. **At 16,000 states
  option A is faster on ignition and burning** (22.8 against 27.5 s, 6.2
  against 9.2 s): its kernels run with full warps and its own occupancy,
  while option C's thread-per-state kernel loses lanes to states that finish
  early (13.5 of 32 active on burning, 21.2 on ignition) and runs at 22.6%
  achieved occupancy (`docs/profiling.md`, "Option C kernel").
- **Neither beats the CPU with chemistry here, except option A on burning
  16,000** (1.36×). Option C wins only cold batches (up to 9.6× at 16,000).
- **Mixed is bound by the slowest state:** option C's time hardly changes
  with n (2.7, 3.3, 6.1 s) and its slowest state runs about 1000 steps on one
  thread. The CPU does the whole 16,000-state batch in 0.70 s.
- **Run-to-run spread on this laptop is large:** CPU times of the same
  batches measured earlier the same day were 6.67 s (burning 16,000, against
  8.42 s here) and 18.2 s (ignition 16,000, against 20.8 s). Treat single
  ratios within about 25% as ties.

## Option C on the A30 (2026-11-13)

The ODE bench with `gpu_rosw` on the cluster (`bench/sge_ode_bench.sh`, job
650601, commit 723ee3f): NVIDIA A30 (driver 565.57.01) against an AMD EPYC
9684X on the job's 16 threads (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`),
Release, H2/CO, GRI 3.0 and CRECK 114 at 1000, 4000 and 16,000 states, one
run per point. CSV: `bench/results/ode_node-c-2_20261113-1208.csv` (no
plots: the cluster's Python has no matplotlib). "Best CPU" is the faster of
CVODE with and without `Y >= 0`; A in parentheses: batch steps; C: the
slowest state's accepted steps. A / C below 1: option A is faster; C / CPU
below 1: option C beats the CPU.

| Mechanism | Batch | n | Best CPU | GPU A (steps) | GPU C (steps) | A / C | C / CPU |
|---|---|---|---|---|---|---|---|
| H2/CO | cold | 16,000 | 0.045 s | 0.037 s (4) | 0.021 s (1) | 1.8 | 0.47 |
| H2/CO | ignition | 16,000 | 2.65 s | 3.07 s (2,259) | 4.40 s (1,098) | 0.70 | 1.7 |
| H2/CO | burning | 16,000 | 0.988 s | 0.881 s (567) | 1.50 s (443) | 0.59 | 1.5 |
| H2/CO | mixed | 16,000 | 0.071 s | 1.78 s (1,338) | 2.36 s (1,074) | 0.76 | 33 |
| GRI 3.0 | cold | 16,000 | 0.313 s | 0.103 s (3) | 0.058 s (1) | 1.8 | 0.19 |
| GRI 3.0 | ignition | 16,000 | 3.54 s | 9.22 s (1,542) | 22.1 s (895) | 0.42 | 6.2 |
| GRI 3.0 | burning | 16,000 | 5.99 s | 12.4 s (2,078) | 21.4 s (846) | 0.58 | 3.6 |
| GRI 3.0 | mixed | 16,000 | 0.337 s | 6.75 s (1,058) | 11.2 s (882) | 0.60 | 33 |
| CRECK 114 | cold | 16,000 | 4.84 s | 0.378 s (3) | 0.168 s (1) | 2.2 | 0.035 |
| CRECK 114 | ignition | 16,000 | 33.3 s | 52.6 s (2,103) | 105 s (852) | 0.50 | 3.2 |
| CRECK 114 | burning | 16,000 | 51.4 s | 65.8 s (2,819) | 105 s (826) | 0.63 | 2.0 |
| CRECK 114 | mixed | 16,000 | 5.10 s | 34.1 s (1,363) | 55.4 s (830) | 0.62 | 11 |
| CRECK 114 | ignition | 1000 | 2.19 s | 31.4 s (2,035) | 62.3 s (852) | 0.50 | 28 |
| CRECK 114 | burning | 1000 | 3.28 s | 37.8 s (2,672) | 60.1 s (826) | 0.63 | 18 |

What it shows:

- **Option A is faster than option C on every batch with chemistry**, at
  every n (A / C 0.075-0.76), unlike the laptop, where C won up to 4000
  states. Option C wins only the cold batches (one step per state), where it
  beats the CPU too: CRECK 114 cold at 16,000, 0.168 s against 4.84 s.
- **Option C's time is its slowest state's chain.** It hardly depends on n
  (CRECK 114 ignition: 62, 76, 105 s at 1000, 4000, 16,000 states, always
  852 steps for the slowest state): 73 to 123 ms per step of that state, on
  one thread. A has more steps (2,103) but each is a full-width batch step
  (23 ms). Shortening the chain needs parallelism inside a state
  (warp- or block-per-state, M3.8), not more states.
- **Both options gained about the same over the laptop on H2/CO** (16,000
  states, against "Option C on the laptop" above): C 6.3x on ignition and
  6.1x on burning, A 7.4x and 7.0x. The CPU side changed too (16 EPYC
  threads against 8 laptop threads), so the ratios to the CPU are not
  comparable between the two tables.
- The CRECK 114 validation of option C (end states and steps against the CPU
  twin, 200 states, 2026-11-17) is in `docs/rosenbrock.md`, "On the A30, and
  CRECK 114".

## Option C warp-per-state on the A30 (2026-11-17)

The same bench after option C became warp-per-state with adaptive Jacobian
reuse (`docs/rosenbrock.md`, "Optimizations (2026-11-17)"): job 652439,
node-c-2, NVIDIA A30 (driver 565.57.01) against the AMD EPYC 9684X on 16
threads, Release, binaries of commit 79b2f17, script of f67cadf:

```bash
qsub -l h_rt=14:00:00 bench/sge_ode_bench.sh --mech "hydrogen gri30 creck2003_c1c3_ht_114" \
     --n "1000 4000 16000" --cpu1 0 --rosw-age "1 20" --gpu-reps 2
```

CSV: `bench/results/ode_node-c-2_20261117-1646.csv`. Every GPU measurement
ran twice (this node adds up to a few seconds to some runs with nothing else
on the GPU: `docs/rosenbrock.md`, "On the A30 (2026-11-17)"); the table gives
the faster of the two, the CPU ran once. Steps: option A's batch steps,
option C's slowest state. C / CPU and A / C below 1: C beats the CPU, A beats
C.

| Mechanism | Batch | n | Best CPU | GPU A (steps) | GPU C, age 1 (steps) | GPU C, age 20 | C / CPU (age 1, 20) | A / C (age 1) |
|---|---|---|---|---|---|---|---|---|
| H2/CO | cold | 1,000 | 0.027 s | 0.029 s (4) | 0.015 s (1) | 0.034 s | 0.56, 1.3 | 1.9 |
| H2/CO | cold | 4,000 | 0.026 s | 0.022 s (4) | 0.078 s (1) | 0.022 s | 3, 0.85 | 0.28 |
| H2/CO | cold | 16,000 | 0.046 s | 0.133 s (4) | 0.033 s (1) | 0.044 s | 0.72, 0.96 | 4 |
| H2/CO | ignition | 1,000 | 0.17 s | 1.62 s (2,257) | 0.503 s (1,098) | 0.504 s | 3, 3 | 3.2 |
| H2/CO | ignition | 4,000 | 0.671 s | 1.88 s (2,183) | 1.57 s (1,098) | 1.76 s | 2.3, 2.6 | 1.2 |
| H2/CO | ignition | 16,000 | 2.68 s | 3.02 s (2,200) | 5.83 s (1,098) | 6.64 s | 2.2, 2.5 | 0.52 |
| H2/CO | burning | 1,000 | 0.064 s | 0.375 s (556) | 0.161 s (443) | 0.188 s | 2.5, 2.9 | 2.3 |
| H2/CO | burning | 4,000 | 0.254 s | 0.421 s (508) | 0.398 s (443) | 0.521 s | 1.6, 2.1 | 1.1 |
| H2/CO | burning | 16,000 | 0.993 s | 0.825 s (553) | 1.33 s (443) | 1.85 s | 1.3, 1.9 | 0.62 |
| H2/CO | mixed | 1,000 | 0.006 s | 0.56 s (894) | 0.217 s (1,000) | 0.185 s | 36, 31 | 2.6 |
| H2/CO | mixed | 4,000 | 0.021 s | 0.685 s (778) | 0.215 s (975) | 0.183 s | 10, 8.7 | 3.2 |
| H2/CO | mixed | 16,000 | 0.072 s | 1.68 s (1,265) | 0.25 s (1,074) | 0.226 s | 3.5, 3.1 | 6.7 |
| GRI 3.0 | cold | 1,000 | 0.021 s | 0.038 s (3) | 0.031 s (1) | 0.018 s | 1.5, 0.86 | 1.2 |
| GRI 3.0 | cold | 4,000 | 0.081 s | 0.063 s (3) | 0.03 s (1) | 0.029 s | 0.37, 0.36 | 2.1 |
| GRI 3.0 | cold | 16,000 | 0.318 s | 0.091 s (3) | 0.059 s (1) | 0.059 s | 0.19, 0.19 | 1.5 |
| GRI 3.0 | ignition | 1,000 | 0.232 s | 5.17 s (1,631) | 0.879 s (895) | 0.873 s | 3.8, 3.8 | 5.9 |
| GRI 3.0 | ignition | 4,000 | 0.896 s | 6.03 s (1,531) | 2.24 s (895) | 2.35 s | 2.5, 2.6 | 2.7 |
| GRI 3.0 | ignition | 16,000 | 3.58 s | 8.35 s (1,366) | 7.29 s (895) | 8.14 s | 2, 2.3 | 1.1 |
| GRI 3.0 | burning | 1,000 | 0.385 s | 6.79 s (2,099) | 1.05 s (846) | 1.29 s | 2.7, 3.4 | 6.5 |
| GRI 3.0 | burning | 4,000 | 1.52 s | 7.91 s (1,983) | 3.24 s (846) | 3.27 s | 2.1, 2.2 | 2.4 |
| GRI 3.0 | burning | 16,000 | 6.05 s | 11.3 s (1,904) | 11.7 s (846) | 12.1 s | 1.9, 2 | 0.96 |
| GRI 3.0 | mixed | 1,000 | 0.028 s | 0.424 s (128) | 0.375 s (467) | 0.273 s | 13, 9.8 | 1.1 |
| GRI 3.0 | mixed | 4,000 | 0.093 s | 1.88 s (435) | 0.577 s (716) | 0.455 s | 6.2, 4.9 | 3.3 |
| GRI 3.0 | mixed | 16,000 | 0.344 s | 5.93 s (913) | 2.5 s (882) | 1.69 s | 7.3, 4.9 | 2.4 |
| CRECK 114 | cold | 1,000 | 0.31 s | 0.791 s (3) | 2.03 s (1) | 0.905 s | 6.5, 2.9 | 0.39 |
| CRECK 114 | cold | 4,000 | 1.23 s | 0.217 s (3) | 0.08 s (1) | 0.086 s | 0.065, 0.07 | 2.7 |
| CRECK 114 | cold | 16,000 | 4.88 s | 0.339 s (3) | 0.257 s (1) | 0.278 s | 0.053, 0.057 | 1.3 |
| CRECK 114 | ignition | 1,000 | 2.21 s | 30.6 s (2,038) | 3.84 s (852) | 3.48 s | 1.7, 1.6 | 8 |
| CRECK 114 | ignition | 4,000 | 8.43 s | 37.3 s (2,130) | 8.97 s (852) | 8.97 s | 1.1, 1.1 | 4.2 |
| CRECK 114 | ignition | 16,000 | 33.6 s | 51 s (2,123) | 29.7 s (852) | 30.8 s | 0.88, 0.92 | 1.7 |
| CRECK 114 | burning | 1,000 | 3.3 s | 40.4 s (2,823) | 4.44 s (826) | 4.12 s | 1.3, 1.2 | 9.1 |
| CRECK 114 | burning | 4,000 | 13 s | 48.2 s (2,873) | 13.7 s (826) | 13.8 s | 1.1, 1.1 | 3.5 |
| CRECK 114 | burning | 16,000 | 51.8 s | 68.5 s (2,908) | 50.5 s (826) | 50.1 s | 0.97, 0.97 | 1.4 |
| CRECK 114 | mixed | 1,000 | 0.377 s | 5.28 s (286) | 2.3 s (450) | 2.04 s | 6.1, 5.4 | 2.3 |
| CRECK 114 | mixed | 4,000 | 1.34 s | 12.1 s (656) | 2.88 s (650) | 2.7 s | 2.1, 2 | 4.2 |
| CRECK 114 | mixed | 16,000 | 5.16 s | 30.7 s (1,291) | 3.61 s (830) | 3.23 s | 0.7, 0.63 | 8.5 |

What it shows:

- **Option C beats the CPU on CRECK 114 at 16,000 states** (ignition 0.88,
  burning 0.97, mixed 0.63 at age 20), and on every cold batch from 4000
  states (at the better of the two ages). On H2/CO and GRI with chemistry it is still 1.3 to 2.5 times
  slower at 16,000 states, and further behind at 1000-4000, where the CPU
  takes fractions of a second. Against the thread-per-state kernel of job
  650601 (16,000 states, "Option C on the A30" above), C / CPU went from 6.2
  to 2.0 (GRI ignition), 3.6 to 1.9 (GRI burning), 3.2 to 0.88 (CRECK 114
  ignition), 11 to 0.63 (CRECK 114 mixed), 33 to 3.1-4.9 (the mixed batches).
- **Option C now beats option A on 31 of the 36 points** (A / C at age 1 up
  to 9.8, CRECK 114 burning at 1000). With chemistry, A is ahead only at
  16,000 states on H2/CO ignition (0.52) and burning (0.62); GRI burning at
  16,000 is a tie (0.96). The other two are cold batches where both age-1
  runs of C look hit by the node's noise (H2/CO 4000: 0.078 and 0.367 s,
  0.022 s at age 20; CRECK 114 1000: 2.03 and 3.85 s, 0.905 s at age 20).
- **H2/CO got slower warp-per-state at 16,000 states** (ignition 5.83 s
  against 4.40 s thread-per-state in job 650601): its 30-odd reactions and
  11 species leave most of a warp's lanes idle, while 16,000 states keep a
  thread-per-state kernel full. The thread kernel is still there
  (`RoswBatchOptions::warp_per_state = false`); choosing by mechanism size
  is not automated.
- **Jacobian age 20 pays only where reuse works:** the mixed batches
  (GRI 16,000: 2.50 to 1.69 s) and CRECK 114 at 1000; on the ignition and
  burning batches it is within the noise or slower, as on the laptop.

## Option A warp-per-state against option C and the CPU, A30 (2026-11-18)

The run that decides the default option. Job 652698 on node-c-2: NVIDIA A30
(driver 565.57.01) against the AMD EPYC 9684X on 16 threads, Release. The
binaries are commit 6e17e53 plus the uncommitted tree of 2026-11-18. In that
tree option A runs `WarpBatch` (32 lanes, `gpu_lu`) or the thread-per-state
kernels (`--cvode-lanes 0`, `gpu_lu_thread`), and option C picks its lanes
automatically (8 on H2/CO, 32 on GRI and CRECK 114). Every GPU run was
repeated three times and the tables give the fastest; the CPU ran once on the
synthetic batches and twice on the Fatehi data. Script: `ode_ab.sge` (on the
cluster in `gpu/ode-ab/`). Raw outputs are in `bench/results/ode_ab_652698/`
(git-ignored), with the Fatehi CSV cleaned in `fatehi_652698_clean.csv`:
`grep` in the job picked up a `-n` alias from `~/.bashrc`.

### Fatehi replays (Solid-gas-88)

These are the six replay halves of steps 134064 to 134066 from the 2026-11-16
dump (`docs/snapshot.md`), run at the run's tolerances (rtol 1.19e-5, atol
1e-10). The CPU column is CVODE with `Y >= 0`, the CPU's best setup. Steps
mean option A's batch steps and option C's slowest state. Errors are the
maximum against the CPU end states, in tolerance units.

| Replay | CPU, 16 threads | A warp | A thread | C, age 1 | C, age 20 | Steps A, C | Error A, C |
|---|---|---|---|---|---|---|---|
| 134064, half 1 | 1.42 s | 0.559 s | 0.748 s | 0.345 s | 0.286 s | 43, 52 | 338, 150 |
| 134064, half 2 | 2.72 s | 0.707 s | 1.08 s | 1.31 s | 0.997 s | 81, 79 | 38, 37 |
| 134065, half 1 | 1.45 s | 0.518 s | 0.668 s | 0.323 s | 0.273 s | 38, 35 | 120, 118 |
| 134065, half 2 | 2.71 s | 0.811 s | 1.10 s | 1.30 s | 1.04 s | 81, 80 | 34, 33 |
| 134066, half 1 | 1.43 s | 0.453 s | 0.697 s | 0.323 s | 0.225 s | 40, 33 | 117, 121 |
| 134066, half 2 | 2.53 s | 0.733 s | 0.993 s | 1.11 s | 0.856 s | 73, 66 | 152, 27 |
| **Sum** | **12.25 s** | **3.78 s** | **5.29 s** | **4.72 s** | **3.68 s** | | |

The GPU times scatter widely from run to run: the three repetitions of one
method differ by up to 2× (one A warp run took 7.2 s against 0.45 s), with
nothing else running on the GPU. Summing the medians instead of the minima
gives 4.00 s for A warp and 3.98 s for C at age 20.

### Synthetic batches

These are the batches of job 652439 above. The last two columns are ratios:
in "A warp / C", a value below 1 means A beats C, comparing against C at its
better age; in "Best GPU / CPU", a value below 1 means the GPU wins.

| Mechanism | Batch | n | Best CPU | A warp (steps) | A thread | C, age 1 (steps) | C, age 20 | A warp / C (better age) | Best GPU / CPU |
|---|---|---|---|---|---|---|---|---|---|
| H2/CO | cold | 1,000 | 0.004 s | 0.075 s (4) | 0.151 s | 0.071 s (1) | 0.156 s | 1.1 | 18 |
| H2/CO | cold | 4,000 | 0.012 s | 0.065 s (4) | 0.066 s | 0.057 s (1) | 0.052 s | 1.2 | 4.3 |
| H2/CO | cold | 16,000 | 0.046 s | 0.044 s (4) | 0.095 s | 0.034 s (1) | 0.022 s | 2 | 0.48 |
| H2/CO | ignition | 1,000 | 0.17 s | 0.879 s (2,406) | 1.6 s | 0.843 s (1,098) | 0.811 s | 1.1 | 4.8 |
| H2/CO | ignition | 4,000 | 0.668 s | 1.18 s (2,268) | 1.93 s | 1.44 s (1,098) | 2.63 s | 0.82 | 1.8 |
| H2/CO | ignition | 16,000 | 2.67 s | 3.64 s (2,365) | 3.23 s | 4.29 s (1,098) | 10.4 s | 0.85 | 1.2 |
| H2/CO | burning | 1,000 | 0.073 s | 0.471 s (565) | 0.654 s | 0.439 s (443) | 0.579 s | 1.1 | 6 |
| H2/CO | burning | 4,000 | 0.251 s | 0.705 s (549) | 1.04 s | 0.63 s (443) | 0.947 s | 1.1 | 2.5 |
| H2/CO | burning | 16,000 | 0.991 s | 0.92 s (585) | 0.85 s | 1.43 s (443) | 2.83 s | 0.65 | 0.86 |
| H2/CO | mixed | 1,000 | 0.006 s | 0.307 s (807) | 0.583 s | 0.396 s (1,000) | 0.283 s | 1.1 | 47 |
| H2/CO | mixed | 4,000 | 0.02 s | 0.509 s (800) | 0.737 s | 0.335 s (975) | 0.32 s | 1.6 | 16 |
| H2/CO | mixed | 16,000 | 0.072 s | 2.02 s (1,385) | 1.64 s | 0.522 s (1,074) | 0.332 s | 6.1 | 4.6 |
| GRI 3.0 | cold | 1,000 | 0.021 s | 0.019 s (3) | 0.051 s | 0.024 s (1) | 0.019 s | 1 | 0.9 |
| GRI 3.0 | cold | 4,000 | 0.08 s | 0.096 s (3) | 0.071 s | 0.025 s (1) | 0.031 s | 3.8 | 0.31 |
| GRI 3.0 | cold | 16,000 | 0.315 s | 0.088 s (3) | 0.111 s | 0.059 s (1) | 0.061 s | 1.5 | 0.19 |
| GRI 3.0 | ignition | 1,000 | 0.232 s | 1.22 s (1,630) | 5.11 s | 0.889 s (895) | 0.842 s | 1.5 | 3.6 |
| GRI 3.0 | ignition | 4,000 | 0.895 s | 2.6 s (1,396) | 6.25 s | 2.22 s (895) | 2.37 s | 1.2 | 2.5 |
| GRI 3.0 | ignition | 16,000 | 3.57 s | 8.97 s (1,627) | 8.91 s | 7.32 s (895) | 8.23 s | 1.2 | 2 |
| GRI 3.0 | burning | 1,000 | 0.383 s | 1.56 s (2,061) | 6.69 s | 1.06 s (846) | 1.03 s | 1.5 | 2.7 |
| GRI 3.0 | burning | 4,000 | 1.51 s | 3.36 s (2,072) | 7.88 s | 3.24 s (846) | 3.33 s | 1 | 2.1 |
| GRI 3.0 | burning | 16,000 | 6.05 s | 11.3 s (1,997) | 12.4 s | 11.8 s (846) | 12.3 s | 0.96 | 1.9 |
| GRI 3.0 | mixed | 1,000 | 0.027 s | 0.108 s (128) | 0.453 s | 0.369 s (467) | 0.267 s | 0.4 | 4 |
| GRI 3.0 | mixed | 4,000 | 0.092 s | 0.826 s (487) | 2 s | 0.58 s (716) | 0.493 s | 1.7 | 5.4 |
| GRI 3.0 | mixed | 16,000 | 0.342 s | 5.9 s (1,037) | 5.87 s | 0.74 s (882) | 0.647 s | 9.1 | 1.9 |
| CRECK 114 | cold | 1,000 | 0.309 s | 0.044 s (3) | 0.181 s | 0.029 s (1) | 0.026 s | 1.7 | 0.084 |
| CRECK 114 | cold | 4,000 | 1.23 s | 0.092 s (3) | 0.214 s | 0.094 s (1) | 0.081 s | 1.1 | 0.066 |
| CRECK 114 | cold | 16,000 | 4.88 s | 0.309 s (3) | 0.58 s | 0.271 s (1) | 0.33 s | 1.1 | 0.055 |
| CRECK 114 | ignition | 1,000 | 2.2 s | 5.82 s (2,101) | 30.4 s | 3.85 s (852) | 3.68 s | 1.6 | 1.7 |
| CRECK 114 | ignition | 4,000 | 8.41 s | 15.8 s (2,100) | 39.8 s | 9.04 s (852) | 9 s | 1.8 | 1.1 |
| CRECK 114 | ignition | 16,000 | 33.6 s | 56.6 s (2,107) | 49.8 s | 29.9 s (852) | 30.9 s | 1.9 | 0.89 |
| CRECK 114 | burning | 1,000 | 3.3 s | 7.52 s (2,752) | 37.9 s | 4.35 s (826) | 4.14 s | 1.8 | 1.3 |
| CRECK 114 | burning | 4,000 | 12.9 s | 21.3 s (3,005) | 49 s | 13.6 s (826) | 13.5 s | 1.6 | 1 |
| CRECK 114 | burning | 16,000 | 51.7 s | 77.8 s (2,794) | 64.5 s | 50.3 s (826) | 49.9 s | 1.6 | 0.97 |
| CRECK 114 | mixed | 1,000 | 0.373 s | 0.849 s (286) | 4.49 s | 1.46 s (450) | 1.2 s | 0.71 | 2.3 |
| CRECK 114 | mixed | 4,000 | 1.34 s | 4.89 s (685) | 11.3 s | 2.21 s (650) | 1.88 s | 2.6 | 1.4 |
| CRECK 114 | mixed | 16,000 | 5.16 s | 35.3 s (1,309) | 29.6 s | 2.97 s (830) | 2.9 s | 12 | 0.56 |

What it shows:

- **On the Fatehi workload, option A with `WarpBatch` and option C at age 20
  tie**: 3.78 s against 3.68 s for the three steps, 3.2 to 3.3 times faster
  than 16 EPYC threads. The two options trade wins by half step. C is ahead
  on the easy first halves (0.23 to 0.29 s against 0.45 to 0.56 s), where
  its states finish in a few steps. A is ahead on the hard second halves
  (0.71 to 0.81 s against 0.86 to 1.04 s), where the whole batch shares 73 to
  81 steps and the slowest states need 66 to 80 anyway. C's errors against
  the CPU are equal or smaller (27 against 152 on 134066, half 2).
- **On the Fatehi data, `WarpBatch` gained 1.4× over the thread kernels in
  option A** (5.29 → 3.78 s). That moved A from 1.4× behind C at age 20 to
  level with it.
- **On the synthetic batches, option C is ahead on 30 of 36 points.** A warp
  wins on CRECK 114 mixed at 1000 states, GRI mixed at 1000, GRI burning at
  16,000, and H2/CO ignition at 4000 and 16,000 and burning at 16,000. A's
  shared step size still costs it most on the mixed batches: CRECK 114 at
  16,000 takes 35 s with A against 2.9 s with C.
- **`WarpBatch` beats the thread kernels on 27 of 36 synthetic points.** The
  gain is largest where there are few states for many species: CRECK 114
  ignition and burning at 1000 states run 5× faster (30.4 → 5.8 s), and at
  4000, 2.3 to 2.5× faster. The thread kernels stay ahead on CRECK 114 at
  16,000 states, with chemistry by 10 to 20% (ignition 49.8 against 56.6 s),
  and with H2/CO at 16,000. This is what the per-call sweep predicted
  (`docs/cvode_batch.md`, "On the A30").
- **The GPU beats the CPU on 11 of 36 synthetic points**: every GRI 3.0 and
  CRECK 114 cold batch, H2/CO cold at 16,000, CRECK
  114 at 16,000 states (ignition, burning and mixed, all with C), and H2/CO
  burning at 16,000.
- **Jacobian age 20 does not win everywhere.** It is better on the Fatehi
  data (3.68 against 4.72 s) and on the mixed batches. It is much worse on
  H2/CO ignition at 16,000 states (10.4 against 4.3 s at age 1).
- **Run-to-run noise on node-c-2 is still there.** For example, C at age 1 on
  GRI mixed at 16,000 took 6.96, 0.763 and 0.740 s. Compare jobs only through
  minima of several runs.

## Options A and C on CRECK 368 and 621, A30 (2026-11-18)

Job 652729 ran on node-c-2 (A30, driver 565.57.01, Release, sm_80), on the
same build as job 652698. It ran GPU only:

- **Option A:** `test_cvode_batch --solver lu --lanes 32`.
- **Option C:** `test_rosw_batch --twin 0`, at Jacobian age 1 and 20.

Each method ran twice, and the table takes the faster run. The tolerances
are those of `run_ode_bench.sh` (rtol 1e-7, atol_Y 1e-12, atol_T 1e-6). The
datasets and the CPU times come from the 2026-11-05 jobs on the same node
(`ode_node-c-2_20261105-1826.csv`, `-2030.csv`), which used the same RHS:

- **Best CPU:** 16 threads of serial CVODE, dense, with a difference-quotient
  Jacobian, the faster of with and without Y >= 0.
- **A thread, 11-05:** option A on the thread kernels as of that day,
  repeated here for reference only. It was not rerun.

CRECK 621 at 16,000 states was not run. A would need about 24 GB, and no
dataset exists. The peak GPU memory was 13.8 GB, for A on CRECK 368 at
16,000. The data are in `bench/results/ode_large_652729/` (git-ignored),
together with `table.md`.

| Mechanism | n | Batch | Best CPU | A thread, 11-05 | A warp (steps) | C age 1 (max steps) | C age 20 | A warp / best C | Best GPU / CPU |
|---|---|---|---|---|---|---|---|---|---|
| CRECK 368 | 1,000 | cold | 3.68 s | 1.85 s | 0.50 s (3) | 0.32 s (1) | 0.28 s | 1.79 | 13.2 |
| CRECK 368 | 1,000 | ignition | 19.7 s | 247 s | 40.1 s (1805) | 31.0 s (698) | 31.4 s | 1.29 | 0.63 |
| CRECK 368 | 1,000 | burning | 29.9 s | 341 s | 57.1 s (2709) | 41.1 s (676) | 39.2 s | 1.46 | 0.76 |
| CRECK 368 | 1,000 | mixed | 4.22 s | 26.5 s | 4.75 s (190) | 8.81 s (369) | 7.99 s | 0.59 | 0.89 |
| CRECK 368 | 4,000 | cold | 14.6 s | 2.05 s | 0.81 s (3) | 0.60 s (1) | 0.79 s | 1.35 | 24.2 |
| CRECK 368 | 4,000 | ignition | 75.6 s | 242 s | 147 s (1853) | 81.2 s (698) | 82.5 s | 1.81 | 0.93 |
| CRECK 368 | 4,000 | burning | 117 s | 414 s | 201 s (2655) | 131 s (676) | 127 s | 1.59 | 0.92 |
| CRECK 368 | 4,000 | mixed | 15.4 s | 90.1 s | 47.0 s (580) | 13.4 s (533) | 12.7 s | 3.69 | 1.21 |
| CRECK 368 | 16,000 | cold | 58.1 s | 3.16 s | 3.27 s (3) | 2.60 s (1) | 2.61 s | 1.26 | 22.4 |
| CRECK 368 | 16,000 | ignition | 301 s | 426 s | 529 s (1974) | 286 s (698) | 286 s | 1.85 | 1.05 |
| CRECK 368 | 16,000 | burning | 463 s | 595 s | 710 s (2767) | 489 s (676) | 469 s | 1.51 | 0.99 |
| CRECK 368 | 16,000 | mixed | 60.3 s | 286 s | 380 s (1219) | 19.7 s (680) | 18.6 s | 20.4 | 3.24 |
| CRECK 621 | 1,000 | cold | 11.1 s | 4.15 s | 0.62 s (3) | 0.44 s (1) | 0.47 s | 1.41 | 25.1 |
| CRECK 621 | 1,000 | ignition | 61.3 s | 502 s | 93.2 s (1706) | 65.9 s (645) | 66.7 s | 1.41 | 0.93 |
| CRECK 621 | 1,000 | burning | 91.6 s | 683 s | 144 s (2654) | 98.3 s (626) | 95.2 s | 1.51 | 0.96 |
| CRECK 621 | 1,000 | mixed | 12.8 s | 62.4 s | 12.3 s (211) | 16.9 s (338) | 15.6 s | 0.78 | 1.04 |
| CRECK 621 | 4,000 | cold | 44.4 s | 4.57 s | 2.07 s (3) | 1.78 s (1) | 1.72 s | 1.21 | 25.8 |
| CRECK 621 | 4,000 | ignition | 235 s | 553 s | 338 s (1805) | 198 s (645) | 202 s | 1.71 | 1.19 |
| CRECK 621 | 4,000 | burning | 356 s | 800 s | 478 s (2446) | 324 s (626) | 319 s | 1.50 | 1.12 |
| CRECK 621 | 4,000 | mixed | 47.2 s | 162 s | 98.7 s (486) | 26.8 s (489) | 26.8 s | 3.68 | 1.76 |

What it shows:

- **Option C is ahead of A on 18 of 20 points.** It is 1.2 to 1.9 times
  faster on cold, ignition and burning, and 3.7 to 20 times faster on the
  mixed batches at 4000 states and above. A wins only on the mixed batches
  at 1000 states (0.59 and 0.78).
- **At this size, the Jacobian age does not matter.** Age 20 and age 1 are
  within 6% of each other everywhere, inside the node's noise. Age 20 is
  slightly ahead on burning (469 against 489 s on CRECK 368 at 16,000).
  Reusing `J` saves only its evaluation: `I - gamma J` is still factored at
  every attempt, and at 37,000 to 71,000 LU entries the factor dominates.
- **Against 16 EPYC threads, the GPU wins clearly only on cold and mixed.**
  Cold runs 13 to 26 times faster, in one step. Mixed runs 1.2 to 3.2 times
  faster at 4000 states and above. Ignition and burning are a tie at best
  (0.63 to 1.19), even though the CPU runs dense LU with a difference-quotient
  Jacobian on 369 and 622 unknowns.
- **`WarpBatch` helps option A at 1000 and 4000 states, not at 16,000.**
  Against the 11-05 thread kernels, ignition at 1000 drops from 247 to 40 s.
  At 16,000, A warp is slower than they were (529 against 426 s on ignition,
  380 against 286 s on mixed). This repeats the CRECK 114 finding of job
  652698, with the caveat that the 11-05 times come from another day and
  build.
- **The errors against the CPU are of the same order for every GPU method**,
  and as large as on 11-05: 9e3 to 1.7e4 tolerance units on ignition and
  burning. C is about 1.1 times A there, and up to 6 times A on the mixed
  batches. No run failed.
- **Noise:** the median ratio between the two runs is 1.03. The largest
  ratios are all on cold batches, where a run takes a second or two: 3.8 for
  C at age 20 on CRECK 621 at 4000 (1.72 against 6.50 s), and 2.7 for A and
  for C at age 1 on CRECK 368 at 1000. Part of a short run is fixed cost (job
  652750 below).

## Nsight Systems on the A30: fixed costs and launch shapes (2026-11-18)

Job 652750 used the Nsight Systems of CUDA 12.6 with `--trace=cuda`
(the A30 refuses counters, so ncu cannot run there). It ran right after
job 652729, on node-c-2, with the same build. The log is in
`bench/results/nsys_c_652750/`. The `sqlite/` subdirectory holds the four
traces read for the timeline.

A script bug: `prof` reused the global `r` as its report loop variable. As
a result, the report files of C at age 1 and A on the Fatehi runs are named
`…-rcuda_api_sum`, and the second repetition overwrote the first. The
statistics were printed to the log before each overwrite, so every number
below is from the log.

**Fatehi, step 134065, run's tolerances.** All times are in seconds:

| Half | Method | Wall | Kernels | Copies | Rest |
|---|---|---|---|---|---|
| 1 | C age 20 | 0.376, 0.336 | 0.304, 0.280 | 0.007 | 0.065, 0.049 |
| 1 | C age 1 | 0.435, 0.402 | 0.351, 0.335 | 0.007 | 0.077, 0.060 |
| 1 | A warp | 0.693, 0.534 | 0.453, 0.433 | 0.024 | 0.22, 0.08 |
| 2 | C age 20 | 1.103, 1.001 | 1.022, 0.976 | 0.007 | 0.074, 0.018 |
| 2 | C age 1 | 1.621, 1.452 | 1.309, 1.319 | 0.007 | 0.305, 0.126 |
| 2 | A warp | 1.174, 0.825 | 0.698, 0.683 | 0.028 | 0.45, 0.11 |

- **Option C's "rest" is mostly CUDA's lazy module loading.** In the four
  traces read (`sqlite/`), the CUDA API timeline shows one gap of 15 to
  186 ms per call, after the uploads of
  `rosw_batch` and before `WarpStateTables`. That gap is `warp_launch`'s
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. It is the first use of
  `rosw_warp_kernel`, so CUDA 12 loads the module there (the cubin is
  sm_80, so there is no JIT). The other runs' rest, up to 0.31 s for C at
  age 1 on half 2, was not traced apart. The gap varies from run to run: 147 ms on H2/CO
  cold at 4000, whose kernel takes 2.5 ms of a 152 ms wall time, and 15 ms
  on a Fatehi half. Everything else in `rosw_batch` takes about 4 ms:
  allocations, the tables, the copies of the state.
- A probably pays the same cost at its first kernel launch: the longest
  `cudaLaunchKernel` takes 28 to 95 ms. Its remaining host time is the synchronous copies and
  synchronizations of CVODE.
- **This is a cost per process, not per call.** A solver that calls the
  chemistry at every time step pays it once. The benchmarks start a process
  per run, so it inflates the small cases: H2/CO and GRI at 1000 states, the
  easy Fatehi halves, and the first of the repeated runs.
  `CUDA_MODULE_LOADING=EAGER`, or a warm-up call, would move it out of the
  timed region.
- **Option A on `WarpBatch`, per kernel** (half 2, 81 steps, 18 setups, 2
  Jacobians):

  | Kernel | Share of A's GPU time | Per call |
  |---|---|---|
  | `rhs_warp_kernel` | 33% | 2.2 ms |
  | `lu_factor_warp_kernel` | 27% | 10 ms |
  | `lu_solve_warp_kernel` | 16% | 1.1 ms |
  | SUNDIALS' `scaleAddIKernelBCSR` (forms `I - gamma J` before each factor) | 13% | 4.5 to 5.8 ms |
  | `jacobian_warp_kernel` | 6% | — |
  | CVODE's vector kernels | about 4% | — |

  On half 1, `scaleAddI` is 16% of the GPU time: forming `I - gamma J` costs
  half as much as factoring it.

**Option C's launch on the A30.** These are the cold batches at 4000 states
at Jacobian age 20, read from `cuda_gpu_trace`. The A30 has 56 SMs and 64
warps per SM.

| Mechanism | Lanes | Block | Grid (per SM) | Registers per thread | Shared memory per block | Warps per SM | Limited by |
|---|---|---|---|---|---|---|---|
| H2/CO | 8 | 128 | 112 (2) | 202 | 17 KB | 8 | registers |
| GRI 3.0, Solid-gas-88 | 32 | 128 | 112 (2) | 186 | 10 KB, 17 KB | 8 | registers |
| CRECK 368 | 32 | 64 | 224 (4) | 186 | 35 KB | 8 | shared memory |
| CRECK 621 | 32 | 32 | 280 (5) | 186 | 30 KB | 5 | shared memory |

At 186 registers, a warp takes 6144 of an SM's 65,536 registers. The register
file is split into four quarters of 16,384, one per scheduler, and a warp
cannot straddle two, so each quarter holds 2 warps: 8 per SM, whatever the
block size (one-warp blocks give 8 too, `docs/profiling.md`). At 368 and 621
species, the 8(6 ns + 3) bytes of shared memory per state limit occupancy
first, against the A30's 164 KB per SM. Either way, an SM runs 5 to 8 warps
out of 64. The trace cannot say whether that limits speed: that question
needs stall counters, which this node does not expose. CRECK 114 is
missing because its trace CSV came out empty. Its kernel took 73 ms, against
a wall time of 130 ms.

## Option C launch shapes and option A's fused setup, A30 (2026-11-19)

Job 662801 ran on node-c-2 from 16:12 to 19:52 and used the GPU alone. The
script `ode_final.sge` and `build_variants.sh` are kept with the data in
`bench/results/ode_final_662801/` (`final_662801.csv`: one row per run; the
full program output is in `final_662801.log`; the `nvidia-smi` samples are
in `gpu_662801.log`). It is GPU only, with no CPU baseline, and all 408 runs
finished.

- **Part 1**: four builds of option C (prev, base, lb3, w1lb16), on the
  Fatehi halves and on the synthetic batches of jobs 652698 and 652729.
  w1lb16 (one-warp blocks, 128 registers) is the fastest up to CRECK 114
  (Fatehi 2.43 s against base's 3.28 s), and 2 to 3% slower on CRECK 368 and
  621. It is the default since 2026-11-20. The tables are in
  `docs/profiling.md`, "Option C launch shape on the A30".
- **Part 2**: option A with and without the fused setup: 14 to 19% faster
  on Fatehi, with the same steps. The table is in `docs/cvode_batch.md`,
  "Fused setup".

The launch shapes in the table of the previous section are those of the
former default (4-warp blocks, no register cap).

## Analytic integrator test, laptop (2026-11-20)

`bench/analytic_sweep.sh` runs the CPU, option C and option A on the toy
mechanism `tests/kinetics/analytic` at rtol 1e-3 to 1e-10 and compares
every state with its exact end state; `bench/plot_analytic.py` draws
`convergence.png`, `violins.png`, `work.png` and `runaway.png`. The laptop
run (GTX 1650 Ti, Release, 1000 states per batch) is in
`bench/results/analytic_laptop_20261120/` (git-ignored). Method, tables and
findings: `docs/analytic.md`. In short: option C's largest error is a
constant 1.6 to 13 times rtol over seven decades; per-state CVODE's is 10 to
870 times and grows as the tolerance tightens; option A's does not follow
its tolerance. On the thermal runaway every method is 10^2 to 10^5 times its
tolerance, in the states still in their induction period at the end of `dt`.

## Speedup curve (M3.8)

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
  (`make_reference --from pool --n M` at the M3.2 defaults, rtol 1e-12), and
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
`docs/speedup.md` uses. Results: `docs/speedup.md`.

**Is the CPU baseline fair?** `bench/opensmoke_calibration.sh` runs the same
states through `make_reference` and through OpenSMOKE++'s own BatchReactor
parametric analysis (OpenSMOKEppSolvers `src/batchreactor/BatchReactor.cpp`,
the `@OdeSolver OpenSMOKE` BDF, constant pressure): a stoichiometric CH4/air
mixture at T0 evenly spaced from 1000 to 1600 K, 1 atm, dt 1e-3 s, rtol 1e-7
(OpenSMOKE++ has one atol, 1e-12), one thread each (the laptop's BatchReactor
build has no OpenMP). OpenSMOKE++'s time is its process time minus that of a
2-point run (start-up). Laptop, 2026-11-20 (`make_reference` Release):

| Mechanism | States | make_reference | OpenSMOKE++ | OpenSMOKE++ / make_reference | Igniting states |
|---|---|---|---|---|---|
| GRI 3.0 | 1000 | 4.84 ms per state | 5.15 ms | 1.06 | 139 and 141 |
| CRECK 114 | 300 | 35.7 ms | 30.4 ms | 0.85 | 22 and 23 |

The baseline costs what OpenSMOKE++'s own tool costs, within 15%. The end
temperatures agree to a median of 3e-6 K (GRI) and 6e-5 K (CRECK 114). The
largest differences, 523 and 568 K, are states that ignite at the end of dt,
where the physics differ: `make_reference` freezes rho and cp over dt (the
chemistry step of a CFD code), OpenSMOKE++ updates them, which moves the
ignition slightly. Results in `bench/results/calibration_laptop_*/`
(git-ignored).

## Ignition-delay map (M3.9)

`bench/ignition_map.sh <build> [--mech gri30 --fuel CH4 --phis "0.5 1 2"
--pressures "1 10 40" --T-min 1100 --T-max 1700 --n 13 --end-time 0.5
--rtol 1e-7 --atol 1e-12 --dT-max 5]` runs a fuel/air map at constant
pressure twice: through `cusmoke_batchreactor` on the GPU as one input
(`@EquivalenceRatios`, `@Pressures`), and through OpenSMOKE++'s
`OpenSMOKEpp_BatchReactor.sh` as one input per (phi, P) (`--opensmoke none`
skips it). It writes `log.txt` with both wall times.
`bench/plot_ignition_map.py <out>` writes `compare.csv` (every delay from both
tools), `summary.txt` (largest and median difference per criterion, and every
case above 1%) and `ignition_map.png`. Results and method: `docs/batchreactor.md`.
