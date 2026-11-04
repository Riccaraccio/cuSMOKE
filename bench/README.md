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

`bench/run_ode_bench.sh [build-dir] [--mech ...] [--batches ...] [--n "200 1000"] [--cpu1 1] [--spgmr 1] [--nonnegative 1]`
integrates the M3.2 test batches over `dt` = 1e-5 s on the same RHS at the
same tolerances on both sides (rtol 1e-7, atol 1e-12 on Y, 1e-6 K on T), by
default both without the `Y >= 0` constraint (`--nonnegative 1`: both with):

| Column | Meaning |
|---|---|
| `cpu_cvode` | `make_reference`: serial CVODE per state (dense, difference-quotient Jacobian), OpenMP over states; the integration loop only |
| `cpu_cvode_nonneg` | the same with `Y >= 0`, which makes CPU CVODE faster: the CPU's best setup (default runs only) |
| `gpu_lu` | option A, `cvode_batch` with the direct sparse LU; wall time including CVODE setup and transfers |
| `gpu_spgmr` | option A with SPGMR (`--spgmr 1`; slow, see `docs/cvode_batch.md`) |
| `max_err_vs_cpu` | GPU end states against the CPU's, in tolerance units: an agreement check between two runs at the same loose tolerance, not an accuracy measure |

The datasets it builds stay in `bench/results/ode_data_<stamp>/`. At these
tolerances `make_reference`'s element-drift check (1e-10, meant for the
tight reference) can fail (up to 6.7e-10 measured): the script accepts that.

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
