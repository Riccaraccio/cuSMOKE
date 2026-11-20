#!/bin/bash
# M3.8 speedup curve: GPU options C (rosw_batch) and A (cvode_batch) against
# serial CVODE per state on the CPU (make_reference, OpenMP over states),
# against the number of states N, per mechanism and batch, with the accuracy
# of every run against a tight reference. Method: bench/README.md, "Speedup
# curve (M3.8)".
#
#   bench/speedup_bench.sh <build-dir> [options]
#
# For each mechanism and batch (ignition, burning, mixed by default):
#   1. A pool of Nmax states: make_reference <mech> <batch> --n Nmax at the
#      working tolerances. Its integration is the CPU time at N = Nmax. The
#      batches are shuffled, so the first N states of the pool are a random
#      sample of it: every smaller N is the pool's first N states.
#   2. For every N of --sizes up to Nmax: the CPU time (make_reference --from
#      pool --n N), option C (test_rosw_batch --twin 0), option A
#      (test_cvode_batch, up to --a-max). A GPU run shorter than --rep-below
#      seconds is repeated until --gpu-reps runs (rows rep 1, 2, ...).
#   3. The tight reference of the pool's first M states (make_reference --from
#      pool --n M at its M3.2 defaults, rtol 1e-12; docs/reference.md), and
#      every run's first min(M, N) states against it, in units of the working
#      tolerances (compare_batch --states --csv).
# With --fatehi, the same for Basilisk replay datasets (Solid-gas-88, the
# run's tolerances): the pool is the dataset's cells, shuffled
# (make_reference --from --shuffle 1: they come in the grid's order, so its
# first N would be one region of the domain).
#
# Options:
#   --mechs "m:Nmax ..."   mechanisms and their largest N (default below)
#   --sizes "N ..."        (default "100 300 1000 3000 10000 30000 100000")
#   --batches "b ..."      (default "ignition burning mixed")
#   --a-max "m:N ..."      largest N for option A per mechanism (default: Nmax)
#   --tight-m "m:M ..."    states of the tight reference (default 1000)
#   --fatehi "file ..."    replay datasets (default none)
#   --fatehi-mech DIR      their kinetics folder
#   --gpu-reps R           (default 3) --rep-below S (default 20)
#   --timeout S            per run (default 7200)
#   --out DIR              (default bench/results/speedup_<host>_<date>)
#   --keep 1               keep every run's end states (default: pools and
#                          tight references only)
#
# Writes <out>/times.csv (mechanism,batch,n,method,rep,seconds,steps_med,
# steps_max), <out>/accuracy.csv (mechanism,batch,n,method,states,err_med,
# err_p99,err_max,over1), <out>/states/*.csv (per state), <out>/log.txt.
# Times: CPU = make_reference's integration loop on OMP_NUM_THREADS threads;
# GPU = the test's wall time, with setup and transfers (conservative for the
# GPU), CUDA_MODULE_LOADING=EAGER. Plots: bench/plot_speedup.py <out>.
set -uo pipefail

build=${1:?usage: $0 <build-dir> [options]}
shift
mechs="hydrogen:100000 gri30:100000 creck2003_c1c3_ht_114:30000 creck2003_tot_ht_368:10000 creck2003_tot_ht_lt_soot_nox_621:10000"
sizes="100 300 1000 3000 10000 30000 100000"
batches="ignition burning mixed"
a_max=""
tight_m=""
fatehi=""
fatehi_mech=""
gpu_reps=3
rep_below=20
timeout_s=7200
out=""
keep=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mechs) mechs="$2"; shift 2 ;;
    --sizes) sizes="$2"; shift 2 ;;
    --batches) batches="$2"; shift 2 ;;
    --a-max) a_max="$2"; shift 2 ;;
    --tight-m) tight_m="$2"; shift 2 ;;
    --fatehi) fatehi="$2"; shift 2 ;;
    --fatehi-mech) fatehi_mech="$2"; shift 2 ;;
    --gpu-reps) gpu_reps="$2"; shift 2 ;;
    --rep-below) rep_below="$2"; shift 2 ;;
    --timeout) timeout_s="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --keep) keep="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
root=$(cd "$(dirname "$0")/.." && pwd)
build=$(cd "$build" && pwd)
[[ -z "$out" ]] && out=$root/bench/results/speedup_$(hostname -s)_$(date +%Y%m%d-%H%M)
mkdir -p "$out/states" "$out/data"
for e in make_reference test_rosw_batch test_cvode_batch compare_batch; do
  [[ -x $build/$e ]] || { echo "no $build/$e"; exit 1; }
done
if [[ -n "$fatehi" && ! -f "$fatehi_mech/kinetics.xml" ]]; then
  echo "--fatehi needs --fatehi-mech <kinetics folder>"; exit 1
fi

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"
threads="${OMP_NUM_THREADS:-$(nproc)}"
TS=(--rtol 1e-7 --atol-Y 1e-12 --atol-T 1e-6)            # synthetic batches
TF=(--rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10)   # Fatehi: the run's

log=$out/log.txt
times=$out/times.csv
acc=$out/accuracy.csv
[[ -f $times ]] || echo "mechanism,batch,n,method,rep,seconds,steps_med,steps_max" > "$times"
[[ -f $acc ]] || echo "mechanism,batch,n,method,states,err_med,err_p99,err_max,over1" > "$acc"
{
  echo "# speedup_bench $(date -Iseconds) on $(hostname -s), build $build"
  echo "# tree $(git -C "$root" rev-parse --short HEAD 2>/dev/null)$(git -C "$root" diff --quiet 2>/dev/null || echo ' (modified)')"
  echo "# OMP threads $threads, OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES, CUDA_MODULE_LOADING=$CUDA_MODULE_LOADING"
  echo "# mechs $mechs; sizes $sizes; batches $batches; a-max ${a_max:-Nmax}; tight-m ${tight_m:-1000}; gpu-reps $gpu_reps below $rep_below s"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/# GPU /'
  lscpu 2>/dev/null | command grep -E "Model name" | sed 's/^/# CPU /'
  command grep -E "CMAKE_BUILD_TYPE:" "$build/CMakeCache.txt" | sed 's/^/# /'
} | tee -a "$log"

lookup() {  # lookup "m:v m:v" key default
  local kv
  for kv in $1; do [[ ${kv%%:*} == "$2" ]] && { echo "${kv#*:}"; return; }; done
  echo "$3"
}
run() {  # run <label> cmd... : output in $o, exit code in $rc, all into the log
  local label=$1; shift
  echo "=== $label  [$(date +%H:%M:%S)]" >> "$log"
  o=$(timeout "$timeout_s" "$@" < /dev/null 2>&1); rc=$?
  echo "$o" >> "$log"
  if [[ $rc != 0 ]]; then
    echo "$label: FAILED (exit $rc$([[ $rc == 124 ]] && echo ', timeout'))" | tee -a "$log"
    return 1
  fi
}
cpu_t() { echo "$o" | command grep -oE "integration [0-9.]+ s" | command grep -oE "[0-9.]+"; }
gpu_t() { echo "$o" | command grep -oE "[0-9.]+ s wall" | head -1 | command grep -oE "[0-9.]+"; }
steps_of() {  # median,max steps per state of a dataset, via compare_batch against itself
  "$build/compare_batch" "$1" "$1" 2>/dev/null | command grep -oE "result [0-9]+ / [0-9]+" | awk '{print $2","$4}'
}

# bench <mech> <kinetics> <pool> <nmax> <amax> <M> <source> <batch> <tolerances...>
# source: "gen" builds the pool with make_reference's <batch>; a file builds
# it from that dataset's states, shuffled.
bench() {
  local mech=$1 kin=$2 pool=$3 nmax=$4 amax=$5 M=$6 src=$7 batch=$8; shift 8
  local tol=("$@") ns=() n m r t res
  for n in $sizes; do (( n < nmax )) && ns+=("$n"); done
  ns+=("$nmax")
  if [[ ! -f $pool ]]; then
    if [[ $src == gen ]]; then
      run "$mech $batch pool n=$nmax" "$build/make_reference" "$kin" "$batch" "$pool" --n "$nmax" \
          "${tol[@]}" --unconstrained 1 --threads "$threads" || return
    else
      run "$mech $batch pool n=$nmax" "$build/make_reference" "$kin" --from "$src" "$pool" \
          --shuffle 1 "${tol[@]}" --unconstrained 1 --threads "$threads" || return
    fi
    t=$(cpu_t)
    echo "$mech,$batch,$nmax,cpu,1,$t,$(steps_of "$pool")" >> "$times"
    printf "%-34s %-9s n=%-6s %-4s %9.3f s\n" "$mech" "$batch" "$nmax" cpu "$t"
  fi
  for n in "${ns[@]}"; do
    local cpu=$out/data/${mech}_${batch}_${n}_cpu.bin
    if [[ $n == "$nmax" ]]; then
      cpu=$pool
    else
      run "$mech $batch cpu n=$n" "$build/make_reference" "$kin" --from "$pool" "$cpu" --n "$n" \
          "${tol[@]}" --unconstrained 1 --threads "$threads" || continue
      t=$(cpu_t)
      echo "$mech,$batch,$n,cpu,1,$t,$(steps_of "$cpu")" >> "$times"
      printf "%-34s %-9s n=%-6s %-4s %9.3f s\n" "$mech" "$batch" "$n" cpu "$t"
    fi
    for m in C A; do
      [[ $m == A ]] && (( n > amax )) && continue
      res=$out/data/${mech}_${batch}_${n}_${m}.bin
      for (( r = 1; r <= gpu_reps; r++ )); do
        local extra=()
        (( r == 1 )) && extra=(--out "$res")
        if [[ $m == C ]]; then
          run "$mech $batch $m n=$n r$r" "$build/test_rosw_batch" "$kin" "$cpu" "${tol[@]}" \
              --twin 0 --max 1e300 "${extra[@]}" || break
        else
          run "$mech $batch $m n=$n r$r" "$build/test_cvode_batch" "$kin" "$cpu" "${tol[@]}" \
              --max 1e300 "${extra[@]}" || break
        fi
        t=$(gpu_t)
        echo "$mech,$batch,$n,$m,$r,$t,$( (( r == 1 )) && steps_of "$res" || echo ,)" >> "$times"
        printf "%-34s %-9s n=%-6s %-4s %9.3f s  r%d\n" "$mech" "$batch" "$n" "$m" "$t" "$r"
        awk -v t="$t" -v b="$rep_below" 'BEGIN{exit !(t >= b)}' && break
      done
    done
  done
  # Accuracy: the tight reference of the first M states, and every run against it.
  (( M > nmax )) && M=$nmax
  local tight=$out/data/${mech}_${batch}_tight${M}.bin
  if [[ ! -f $tight ]]; then
    run "$mech $batch tight M=$M" "$build/make_reference" "$kin" --from "$pool" "$tight" --n "$M" \
        --threads "$threads" || return
    echo "$mech $batch: tight reference of $M states, $(cpu_t) s" | tee -a "$log"
  fi
  for n in "${ns[@]}"; do
    for m in cpu C A; do
      res=$out/data/${mech}_${batch}_${n}_${m}.bin
      [[ $m == cpu && $n == "$nmax" ]] && res=$pool
      [[ -f $res ]] || continue
      local k=$(( n < M ? n : M ))
      local c
      c=$("$build/compare_batch" "$tight" "$res" --states "$k" "${tol[@]}" \
            --csv "$out/states/${mech}_${batch}_${n}_${m}.csv" 2>&1)
      echo "=== accuracy $mech $batch n=$n $m" >> "$log"; echo "$c" >> "$log"
      echo "$mech,$batch,$n,$m,$k,$(echo "$c" | awk '$1 == "all" {print $3","$4","$5","$7}')" >> "$acc"
      [[ $keep == 1 || $res == "$pool" ]] || rm -f "$res"
    done
    [[ $keep == 1 ]] || rm -f "$out/data/${mech}_${batch}_${n}_cpu.bin"
  done
}

for mn in $mechs; do
  mech=${mn%%:*}
  nmax=${mn#*:}
  kin=$root/tests/kinetics/$mech/kinetics-compiled
  [[ -f $kin/kinetics.xml ]] || { echo "no $kin/kinetics.xml, $mech skipped" | tee -a "$log"; continue; }
  amax=$(lookup "$a_max" "$mech" "$nmax")
  M=$(lookup "$tight_m" "$mech" 1000)
  for b in $batches; do
    bench "$mech" "$kin" "$out/data/${mech}_${b}_pool.bin" "$nmax" "$amax" "$M" gen "$b" "${TS[@]}"
  done
  echo "MECH_DONE $mech $(date -Iseconds)" | tee -a "$log"
done
for f in $fatehi; do
  name=$(basename "$f" .bin)
  n=$(head -c 4000 "$f" | command grep -aoE "^n [0-9]+" | awk '{print $2}')
  [[ -n "$n" ]] || { echo "cannot read n from $f" | tee -a "$log"; continue; }
  bench Solid-gas-88 "$fatehi_mech" "$out/data/Solid-gas-88_${name}_pool.bin" "$n" "$n" \
        "$(lookup "$tight_m" Solid-gas-88 1000)" "$f" "$name" "${TF[@]}"
  echo "FATEHI_DONE $name $(date -Iseconds)" | tee -a "$log"
done
echo "# done $(date -Iseconds)" | tee -a "$log"
