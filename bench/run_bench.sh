#!/usr/bin/env bash
# Runs bench_kinetics on every preprocessed test mechanism and collects one CSV
# per machine in bench/results/. Usage (from the repository root):
#   bench/run_bench.sh [build-dir] [extra bench_kinetics options...]
# e.g. bench/run_bench.sh build --n 64,1024,16384 --cpu-budget 1
# Threads: OMP_NUM_THREADS (default: all cores the job may use).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
build="${1:-$root/build}"
shift || true
bench="$build/bench_kinetics"
[[ -x "$bench" ]] || { echo "no $bench: build first (cmake --build $build)" >&2; exit 1; }

host="$(hostname -s)"
stamp="$(date +%Y%m%d-%H%M)"
out="$root/bench/results"
mkdir -p "$out"
csv="$out/bench_${host}_${stamp}.csv"
log="$out/bench_${host}_${stamp}.log"

# Pin OpenMP threads to cores unless the caller chose otherwise: unpinned
# threads migrate and make the CPU numbers noisy.
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

{
  echo "# $(date -Iseconds) on $host"
  echo "# OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset} OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader || true
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket" || true
} | tee "$log"

for mech in hydrogen gri30 creck2003_c1c3_ht_114 creck2003_tot_ht_368 \
            creck2003_tot_ht_lt_soot_nox_621; do
  dir="$root/tests/kinetics/$mech/kinetics-compiled"
  if [[ ! -f "$dir/kinetics.xml" ]]; then
    echo "skip $mech: not preprocessed" | tee -a "$log"
    continue
  fi
  echo | tee -a "$log"
  "$bench" "$dir" --csv "$csv" "$@" 2>&1 | tee -a "$log"
done
echo -e "\nresults: $csv\nlog:     $log"
