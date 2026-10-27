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
