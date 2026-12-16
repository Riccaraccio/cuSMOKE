#!/bin/bash
# SGE job for bench/run_ode_bench.sh (GPU options A and C against CPU CVODE) on part
# of a shared GPU node. Needs a build with SUNDIALS (docs/sundials.md, "Building it")
# and the preprocessed mechanisms. Submit from the repository root:
#   mkdir -p bench/results && qsub bench/sge_ode_bench.sh [run_ode_bench.sh options...]
#   qsub -v CUSMOKE_NCU=1 bench/sge_ode_bench.sh ...   # also the Nsight Compute budget
# Without options: H2/CO, GRI 3.0 and CRECK 114 at 1000, 4000 and 16,000
# states, CPU on the job's slots only (no serial column: --cpu1 0). The two
# large CRECK mechanisms as a second job (bench/README.md: hours of CPU time,
# and CRECK 621 at 16,000 states needs about 33 GB of GPU memory):
#   qsub -l h_rt=24:00:00 bench/sge_ode_bench.sh --cpu1 0 --n "1000 4000" \
#        --mech "creck2003_tot_ht_368 creck2003_tot_ht_lt_soot_nox_621"
# Plots of both runs together: bench/plot_ode_bench.py <csv> <csv>.
# With CUSMOKE_NCU=1, after the bench: the per-kernel time budget of GRI
# ignition at 16,000 states (docs/profiling.md, "Option A kernels"), if the
# bench generated that dataset, into bench/results/ncu_budget_<host>_<job>.*
#$ -N cusmoke_ode_bench
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o bench/results/sge_ode_$JOB_ID.out
#$ -l h_rt=08:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2  # GPU nodes of acch2.q
#$ -pe smp 16            # SITE: PE name (qconf -spl); 16 threads for the CPU baseline
#$ -binding linear:16    # pin the job to 16 cores of its own (same number as -pe)
cd "${SGE_O_WORKDIR:-$PWD}"

# --- environment: as bench/sge_bench.sh -------------------------------------
shopt -s expand_aliases
source ~/.bashrc
set-gcc-13.2
set -euo pipefail

# --- preflight: fail in seconds, not after the queue wait plus a long run ----
for exe in build/make_reference build/test_cvode_batch build/test_rosw_batch; do
  if [[ ! -x "$exe" ]]; then
    echo "no $exe in $PWD: configure with -DCUSMOKE_USE_SUNDIALS=ON, build, qsub from the repository root" >&2
    exit 1
  fi
  if ldd "$exe" | grep "not found"; then
    echo "missing shared libraries for $exe (see above): fix the environment section" >&2
    exit 1
  fi
done
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
echo "host $(hostname -s), slots ${NSLOTS:-?}, cores in affinity mask $(nproc)"
others="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
if [[ -n "$others" ]]; then
  echo "WARNING: the GPU is in use by other processes; GPU timings will be off:"
  echo "$others"
fi
if [[ "${CUSMOKE_NCU:-0}" == 1 ]] && ! command -v ncu > /dev/null; then
  echo "CUSMOKE_NCU=1 but no ncu on PATH" >&2
  exit 1
fi

export OMP_NUM_THREADS="${NSLOTS:-$(nproc)}"
if (( $(nproc) > OMP_NUM_THREADS )); then
  echo "WARNING: no core binding (mask $(nproc) > $OMP_NUM_THREADS threads); OpenMP pinning off"
  export OMP_PROC_BIND=false
fi

if [[ $# -eq 0 ]]; then
  set -- --mech "hydrogen gri30 creck2003_c1c3_ht_114" --n "1000 4000 16000" --cpu1 0
fi
bench/run_ode_bench.sh build "$@"

# --- optional: Nsight Compute time budget per kernel ------------------------
if [[ "${CUSMOKE_NCU:-0}" == 1 ]]; then
  ds="$(ls -td bench/results/ode_data_*/ | head -1)gri30_ignition_16000.bin"
  if [[ ! -f "$ds" ]]; then
    echo "no $ds: skipping the ncu budget (run the bench with gri30 and n = 16000)"
    exit 0
  fi
  base="bench/results/ncu_budget_$(hostname -s)_${JOB_ID:-local}"
  # Fails at once with ERR_NVGPUCTRPERM if the node restricts GPU counters to admins.
  ncu --metrics gpu__time_duration.sum --launch-skip 20000 --launch-count 3000 --kill on \
      --csv --page raw --log-file "$base.csv" \
      build/test_cvode_batch tests/kinetics/gri30/kinetics-compiled "$ds" --max 1e300 \
      > "$base.out" 2>&1 || { echo "ncu failed, see $base.out"; tail -5 "$base.out"; exit 0; }
  o=$(build/test_cvode_batch tests/kinetics/gri30/kinetics-compiled "$ds" --max 1e300)
  echo "$o" >> "$base.out"
  rhs=$(echo "$o" | grep -oE "= [0-9]+ batch_rhs launches" | grep -oE "[0-9]+")
  steps=$(echo "$o" | grep -oE "steps [0-9]+" | head -1 | grep -oE "[0-9]+")
  python3 -I bench/ncu_budget.py "$base.csv" 16000 "$rhs" "$steps" | tee "$base.txt"
fi
