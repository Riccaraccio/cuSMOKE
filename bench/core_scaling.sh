#!/bin/bash
# CPU strong scaling of the M3.8 baseline: serial CVODE per state
# (make_reference --from, OpenMP over states, schedule(dynamic, 1)) on the
# same states with p = 1 ... all cores, for the core-equivalent and
# cost-equivalent speedups of the GPU (bench/plot_core_scaling.py,
# docs/speedup.md, "Core- and cost-equivalent speedup").
#
#   bench/core_scaling.sh <build-dir> <out-dir> [options] <pool.bin>...
#
# Each pool is a dataset of bench/speedup_bench.sh (<mech>_<batch>_pool.bin,
# shuffled), integrated whole (or its first --n states) at the working
# tolerances of speedup_bench.sh: rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K, or
# the run's for the Fatehi replays (Solid-gas-88_replay-*). The thread
# counts run in decreasing order; below --cap-below threads, a run whose
# time, predicted from the last measured one as linear in 1/p, exceeds --cap
# seconds is skipped.
#
# Threads are pinned one per core, socket by socket (OMP_PLACES built from
# sysfs over the job's affinity mask, OMP_PROC_BIND=close): p up to the cores
# of one socket stays on one socket.
#
# Options:
#   --threads "p ..."    (default "192 128 96 64 48 32 24 16 8 4 2 1",
#                         counts above the cores available are dropped)
#   --cap S              (default 300)
#   --cap-below P        apply the cap only to fewer than P threads (default 24:
#                        24 and up always run, they hold the cost-equivalent point)
#   --n N                first N states of each pool (default: all)
#   --kinetics DIR       kinetics folder of the synthetic mechanisms' parent
#                        (default <repo>/tests/kinetics)
#   --fatehi-mech DIR    kinetics folder of Solid-gas-88
#
# Writes <out>/scaling.csv (mechanism,batch,n,threads,seconds) and
# <out>/log.txt (topology, placement, every make_reference output).
set -uo pipefail

build=${1:?usage: $0 <build-dir> <out-dir> [options] <pool.bin>...}
out=${2:?usage: $0 <build-dir> <out-dir> [options] <pool.bin>...}
shift 2
threads_list="192 128 96 64 48 32 24 16 8 4 2 1"
cap=300
cap_below=24
nsub=""
root=$(cd "$(dirname "$0")/.." && pwd)
kinroot=$root/tests/kinetics
fatehi_mech=""
pools=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads) threads_list="$2"; shift 2 ;;
    --cap) cap="$2"; shift 2 ;;
    --cap-below) cap_below="$2"; shift 2 ;;
    --n) nsub="$2"; shift 2 ;;
    --kinetics) kinroot="$2"; shift 2 ;;
    --fatehi-mech) fatehi_mech="$2"; shift 2 ;;
    -*) echo "unknown option $1"; exit 2 ;;
    *) pools+=("$1"); shift ;;
  esac
done
build=$(cd "$build" && pwd)
[[ -x $build/make_reference ]] || { echo "no $build/make_reference"; exit 1; }
(( ${#pools[@]} > 0 )) || { echo "no pools given"; exit 2; }
mkdir -p "$out"
log=$out/log.txt
csv=$out/scaling.csv
[[ -f $csv ]] || echo "mechanism,batch,n,threads,seconds" > "$csv"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/core_scaling.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# Places: the cores of the affinity mask, socket by socket, one per core
# (the first logical CPU of each core if SMT is on).
mask=$(taskset -cp $$ | awk -F': ' '{print $2}')
expand() {  # "0-3,8" -> "0 1 2 3 8"
  local r a b
  for r in ${1//,/ }; do
    if [[ $r == *-* ]]; then a=${r%-*}; b=${r#*-}; seq "$a" "$b"; else echo "$r"; fi
  done
}
places=$(for c in $(expand "$mask"); do
  t=/sys/devices/system/cpu/cpu$c/topology
  echo "$(cat $t/physical_package_id) $(cat $t/core_id) $c"
done | sort -k1,1n -k2,2n -k3,3n | awk '!seen[$1" "$2]++ {print $1, $3}')
ncores=$(echo "$places" | wc -l)
export OMP_PLACES=$(echo "$places" | awk '{printf "%s{%s}", (NR > 1 ? "," : ""), $2}')
export OMP_PROC_BIND=close
{
  echo "# core_scaling $(date -Iseconds) on $(hostname -s), build $build"
  lscpu | command grep -E "Model name|^Socket|Core\(s\) per|Thread\(s\) per|NUMA node"
  echo "# affinity mask $mask: $ncores cores; per socket: $(echo "$places" | awk '{n[$1]++} END {for (s in n) printf "%s:%d ", s, n[s]}')"
  echo "# OMP_PLACES (first 8) $(echo "$OMP_PLACES" | cut -d, -f1-8) ..."
  echo "# threads $threads_list; cap $cap s below $cap_below threads; n ${nsub:-all}"
  command grep -E "CMAKE_BUILD_TYPE:" "$build/CMakeCache.txt" | sed 's/^/# /'
} | tee -a "$log"

TS=(--rtol 1e-7 --atol-Y 1e-12 --atol-T 1e-6)
TF=(--rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10)

for pool in "${pools[@]}"; do
  name=$(basename "$pool" .bin)
  name=${name%_pool}
  if [[ $name == Solid-gas-88_* ]]; then
    mech=Solid-gas-88; batch=${name#Solid-gas-88_}; kin=$fatehi_mech; tol=("${TF[@]}")
  else
    batch=${name##*_}; mech=${name%_*}; kin=$kinroot/$mech/kinetics-compiled; tol=("${TS[@]}")
  fi
  [[ -f $kin/kinetics.xml ]] || { echo "no $kin/kinetics.xml, $name skipped" | tee -a "$log"; continue; }
  n=$(head -c 4000 "$pool" | command grep -aoE "^n [0-9]+" | awk '{print $2}')
  [[ -n $nsub ]] && (( nsub < n )) && n=$nsub
  last_p="" last_t=""
  for p in $threads_list; do
    (( p > ncores )) && continue
    if [[ -n $last_t ]] && (( p < cap_below )); then
      pred=$(awk -v t="$last_t" -v a="$last_p" -v p="$p" 'BEGIN{printf "%.0f", t * a / p}')
      if (( pred > cap )); then
        echo "$mech $batch n=$n p=$p: skipped, predicted ${pred} s > cap" | tee -a "$log"
        continue
      fi
    fi
    echo "=== $mech $batch n=$n p=$p  [$(date +%H:%M:%S)]" >> "$log"
    o=$(OMP_NUM_THREADS=$p "$build/make_reference" "$kin" --from "$pool" "$tmp/out.bin" --n "$n" \
          "${tol[@]}" --unconstrained 1 --threads "$p" < /dev/null 2>&1)
    rc=$?
    echo "$o" >> "$log"
    rm -f "$tmp/out.bin"
    if [[ $rc != 0 ]]; then echo "$mech $batch n=$n p=$p: FAILED (exit $rc)" | tee -a "$log"; continue; fi
    t=$(echo "$o" | command grep -oE "integration [0-9.]+ s" | command grep -oE "[0-9.]+")
    echo "$mech,$batch,$n,$p,$t" >> "$csv"
    printf "%-34s %-16s n=%-6s p=%-4s %9.3f s\n" "$mech" "$batch" "$n" "$p" "$t" | tee -a "$log"
    last_p=$p last_t=$t
  done
done
echo "# done $(date -Iseconds)" | tee -a "$log"
