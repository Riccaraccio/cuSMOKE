#!/bin/bash
# Analytic integrator test, tolerance sweep (docs/analytic.md): the toy
# mechanism tests/kinetics/analytic, whose end states are known exactly
# (make_analytic), integrated by the CPU (serial CVODE per state,
# make_reference --from), option C (test_rosw_batch) and option A
# (test_cvode_batch) at a range of tolerances. Every result is compared with
# the exact end states.
#
#   bench/analytic_sweep.sh <build-dir> [options]
#
# Options:
#   --n N            states per batch (default 1000)
#   --rtols "R ..."  relative tolerances (default 1e-3 .. 1e-10, one per decade)
#   --batches "B ..." (default "chain1 chain2 chain3 runaway")
#   --methods "M ..." cpu, C, A (default all three)
#   --threads T      CPU threads (default 4)
#   --timeout S      seconds per run before it is given up (default 900)
#   --out DIR        (default bench/results/analytic_<host>_<date>)
#
# Tolerances: atol_Y = 1e-5 rtol and atol_T = 10 K * rtol, the ratios of the
# working tolerances (rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K). Every method
# runs without the Y >= 0 constraint.
#
# Error of a state, in a norm that does not change with the tolerance:
#   err = max_k |y_k - exact_k| / (|exact_k| + c_k),  c_Y = 1e-5, c_T = 10 K
# (compare_batch --rtol 1 --atol-Y 1e-5 --atol-T 10), i.e. the error in units
# of the tolerance times rtol. A method whose global error is proportional to
# its tolerance gives err ~ rtol.
#
# Writes <out>/summary.csv (one line per batch, method and rtol: wall time,
# steps, median, p99 and largest err), <out>/states/<batch>_<method>_<rtol>.csv
# (compare_batch --csv, one line per state), <out>/log.txt. Plots:
# bench/plot_analytic.py <out>.
set -uo pipefail

build=${1:?usage: $0 <build-dir> [options]}
shift
n=1000
rtols="1e-3 1e-4 1e-5 1e-6 1e-7 1e-8 1e-9 1e-10"
batches="chain1 chain2 chain3 runaway"
methods="cpu C A"
threads=4
timeout_s=900
out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --n) n="$2"; shift 2 ;;
    --rtols) rtols="$2"; shift 2 ;;
    --batches) batches="$2"; shift 2 ;;
    --methods) methods="$2"; shift 2 ;;
    --threads) threads="$2"; shift 2 ;;
    --timeout) timeout_s="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
root=$(cd "$(dirname "$0")/.." && pwd)
mech=$root/tests/kinetics/analytic/kinetics-compiled
[[ -z "$out" ]] && out=$root/bench/results/analytic_$(hostname -s)_$(date +%Y%m%d-%H%M)
mkdir -p "$out/states" "$out/data"
for e in make_analytic compare_batch; do
  [[ -x $build/$e ]] || { echo "no $build/$e"; exit 1; }
done
for m in $methods; do
  case $m in
    cpu) e=make_reference ;; C) e=test_rosw_batch ;; A) e=test_cvode_batch ;;
    *) echo "unknown method $m"; exit 2 ;;
  esac
  [[ -x $build/$e ]] || { echo "no $build/$e (method $m)"; exit 1; }
done
export CUDA_MODULE_LOADING=EAGER
log=$out/log.txt
summary=$out/summary.csv
echo "batch,method,rtol,atol_Y,atol_T,seconds,steps_med,steps_max,err_med,err_p99,err_max" > "$summary"
{
  echo "# analytic_sweep $(date -Iseconds) on $(hostname -s), build $build, n $n, threads $threads"
  echo "# tree $(git -C "$root" rev-parse --short HEAD 2>/dev/null)$(git -C "$root" diff --quiet 2>/dev/null || echo ' (modified)')"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/# GPU /'
} | tee "$log"

for b in $batches; do
  ds=$out/data/$b.bin
  "$build/make_analytic" "$mech" "$b" "$ds" --n "$n" >> "$log" 2>&1 || { echo "make_analytic $b failed"; exit 1; }
  for r in $rtols; do
    aY=$(python3 -c "print(f'{1e-5*$r:.6g}')")
    aT=$(python3 -c "print(f'{10*$r:.6g}')")
    tol=(--rtol "$r" --atol-Y "$aY" --atol-T "$aT")
    for m in $methods; do
      res=$out/data/${b}_${m}_${r}.bin
      case $m in
        cpu) cmd=("$build/make_reference" "$mech" --from "$ds" "$res" "${tol[@]}" --unconstrained 1 --threads "$threads") ;;
        C) cmd=("$build/test_rosw_batch" "$mech" "$ds" "${tol[@]}" --twin 0 --max 1e300 --out "$res") ;;
        A) cmd=("$build/test_cvode_batch" "$mech" "$ds" "${tol[@]}" --max 1e300 --out "$res") ;;
      esac
      echo "=== $b $m rtol $r" >> "$log"
      o=$(timeout "$timeout_s" "${cmd[@]}" < /dev/null 2>&1); rc=$?
      echo "$o" >> "$log"
      if [[ $rc != 0 ]]; then
        echo "$b $m rtol $r: FAILED (exit $rc$([[ $rc == 124 ]] && echo ', timeout'))" | tee -a "$log"
        continue
      fi
      case $m in
        cpu) t=$(echo "$o" | command grep -oE "integration [0-9.]+ s" | command grep -oE "[0-9.]+") ;;
        C) t=$(echo "$o" | command grep -oE "[0-9.]+ s wall" | command grep -oE "[0-9.]+") ;;
        A) t=$(echo "$o" | command grep -oE "[0-9.]+ s wall" | command grep -oE "[0-9.]+") ;;
      esac
      c=$("$build/compare_batch" "$ds" "$res" --rtol 1 --atol-Y 1e-5 --atol-T 10 \
            --csv "$out/states/${b}_${m}_${r}.csv" 2>&1)
      echo "$c" >> "$log"
      st=$(echo "$c" | command grep -oE "result [0-9]+ / [0-9]+" | awk '{print $2","$4}')
      e=$(echo "$c" | awk '$1 == "all" {print $3","$4","$5}')
      echo "$b,$m,$r,$aY,$aT,$t,$st,$e" >> "$summary"
      printf "%-8s %-3s rtol %-6s %8.3f s  steps %-12s err med,p99,max %s\n" "$b" "$m" "$r" "$t" "$st" "$e"
    done
  done
done
echo "# done $(date -Iseconds)" | tee -a "$log"
