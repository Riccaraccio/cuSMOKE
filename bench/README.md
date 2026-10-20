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

Plots (matplotlib, pandas): `python3 bench/plot_bench.py [results.csv]` writes
kernel time, throughput (reactions/s), share of time outside the kernel and
speedup to `bench/results/plots_<csv name>/`. Default: the newest CSV.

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
2. **Build for both GPUs:**
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CUDA_ARCHITECTURES="75;80" -DOpenSMOKEpp_ROOT=/path/to/OpenSMOKEpp
   cmake --build build -j
   ctest --test-dir build      # validate on that GPU before timing it
   ```
3. **Run on a whole node** (the CPU columns use every core the job has; a
   shared node makes them meaningless):
   ```bash
   export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
   bench/run_bench.sh build
   ```
4. Copy `bench/results/bench_<host>_<date>.csv` and `.log` back.

## Caveats

- OpenSMOKE++ is compiled without MKL unless CMake gets
  `-DCUSMOKE_OPENSMOKE_MKL=ON -DMKL_ROOT=...`; then its rate constants use MKL's
  vectorized `exp`, as production builds do. The `build` column says which
  (`Release` or `Release+MKL`); say which one a speedup is against.
- For large N the CPU runs only its first `n_cpu` states (about
  `--cpu-budget` seconds per measurement): its cost per state does not depend
  on N. The CSV records `cpu1_n` and `cpuT_n`.
- The kernel time includes `formation_rates`' host-side work (occupancy query,
  launch). How much of the small-N time that is has not been measured yet.
- Laptop CPUs boost and throttle with temperature: repeat a run, and compare
  medians, before reading much into a 10% difference.
