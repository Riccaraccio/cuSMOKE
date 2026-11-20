#!/bin/bash
# Worst states of a speedup run (bench/speedup_bench.sh, docs/speedup.md):
# reruns the CPU (make_reference --from), option C (test_rosw_batch) and
# option A (test_cvode_batch) at the run's working tolerances on the states of
# each tight reference (<run>/tight/*_tight<M>.bin, the pools' first M
# states), keeping their end states, so that bench/plot_worst_states.py can
# show the error of every species of the worst states. The CPU and option C
# integrate each state on its own, so their end states are those of the run;
# option A's are those of a batch of M states.
#
#   bench/worst_states.sh <build-dir> <run-dir> [--fatehi-mech DIR] [--threads T]
#
# Writes <run>/worst/<mech>_<batch>_{cpu,C,A}.bin and <run>/worst/log.txt.
set -uo pipefail

build=${1:?usage: $0 <build-dir> <run-dir> [options]}
run=${2:?usage: $0 <build-dir> <run-dir> [options]}
shift 2
fatehi_mech=$HOME/OpenSMOKEppInterface/kinetics/biomass/Solid-gas-88/kinetics
threads=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fatehi-mech) fatehi_mech="$2" ;; --threads) threads="$2" ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift 2
done
root=$(cd "$(dirname "$0")/.." && pwd)
out=$run/worst
mkdir -p "$out"
log=$out/log.txt
[[ -f $log ]] || nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sed 's/^/# GPU /' > "$log"
export CUDA_MODULE_LOADING=EAGER
TS=(--rtol 1e-7 --atol-Y 1e-12 --atol-T 1e-6)
TF=(--rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10)

for ref in "$run"/tight/*_tight*.bin; do
  name=$(basename "$ref" .bin)
  name=${name%_tight*}                       # <mech>_<batch>
  mech=$(head -c 2000 "$ref" | command grep -aoE "^mechanism .*" | cut -d' ' -f2)
  if [[ $mech == Solid-gas-88 || $name == Solid-gas-88_* ]]; then
    kin=$fatehi_mech; tol=("${TF[@]}")
  else
    kin=$root/tests/kinetics/$mech/kinetics-compiled; tol=("${TS[@]}")
  fi
  for m in cpu C A; do
    res=$out/${name}_${m}.bin
    [[ -f $res ]] && continue
    echo "=== $name $m [$(date +%H:%M:%S)]" >> "$log"
    case $m in
      cpu) "$build/make_reference" "$kin" --from "$ref" "$res" "${tol[@]}" --unconstrained 1 \
             --threads "$threads" >> "$log" 2>&1 ;;
      C) "$build/test_rosw_batch" "$kin" "$ref" "${tol[@]}" --twin 0 --max 1e300 --out "$res" \
             >> "$log" 2>&1 ;;
      A) "$build/test_cvode_batch" "$kin" "$ref" "${tol[@]}" --max 1e300 --out "$res" >> "$log" 2>&1 ;;
    esac
    [[ -f $res ]] && echo "$name $m done" || echo "$name $m FAILED (see $log)"
  done
done
