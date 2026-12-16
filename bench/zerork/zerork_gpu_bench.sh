#!/bin/bash
# Pair 3 of bench/zerork/README.md: Zero-RK's GPU path against cuSMOKE's options
# C (rosw_batch) and A (cvode_batch), constant pressure, on the states of the
# speedup curve (bench/speedup_bench.sh), with the accuracy of every run.
#
#   bench/zerork/zerork_gpu_bench.sh <cusmoke-build> <zerork_batch> [options]
#
# <zerork_batch> must be built against a Zero-RK with ENABLE_GPU (BUILD.md,
# "GPU"); a CPU-only Zero-RK silently solves everything on the CPU, which the
# driver reports (a WARNING line, copied to the log and the terminal here).
#
# Per mechanism and batch, from the pool <pools>/<mech>_<batch>_pool.bin
# (speedup_bench.sh's: shuffled, so its first N states are a random sample;
# made here with make_reference if missing):
#  1. For every N of --sizes up to Nmax: the first N states (dataset_head.py,
#     nothing integrated), then the methods of --methods:
#       C    test_rosw_batch --twin 0: option C, its defaults (warp-per-state,
#            Jacobian age 20)
#       A    test_cvode_batch: option A, its defaults (direct sparse LU, fused
#            setup), up to --a-max
#       Z    zerork_batch --gpu 1: Zero-RK's defaults (CVODE, SPGMR with its
#            factored sparse preconditioner, analytic J), groups of 1 to
#            --group-max reactors, sorted, cold (no cost history: every
#            reactor costs 1, so the sort does nothing; a CFD code's first call)
#       Zw   the same, warm: one untimed solve, then every solve sorted by the
#            costs of the one before (a CFD run after its first step)
#       Zd   --solver dense: MAGMA's batched dense LU, analytic J, cold, up to
#            --zd-max (n^2 per reactor of the group)
#     C and A: one process per run, repeated while shorter than --rep-below s,
#     up to --gpu-reps runs (rows rep 1, 2, ...), as speedup_bench.sh. Z, Zw,
#     Zd: --zrk-reps solves in one process (rows rep 1, 2, ...); Z's rep 1 also
#     pays the plugin's first-call setup (allocations), the later ones not.
#     With --rtol-factors "1 0.1 ...", every method also runs at the base rtol
#     times each factor (method <M>_x<f>; atol unchanged): at the same nominal
#     rtol the codes are not equally accurate (Zero-RK's SPGMR with a
#     dropped-term preconditioner is less so than C and A; laptop smoke test,
#     H2/CO ignition), so the comparison is error against time (README.md,
#     common ground 3).
#  2. --group-sweep "G ...": at N = Nmax and the base rtol, Zero-RK with n_reactors_max G,
#     unsorted and sorted, warm, for each of --sweep-solvers (default
#     "sparse": methods Zg<G>s0, Zg<G>s1; "dense": Zdg<G>s0, Zdg<G>s1).
#     Zero-RK's sparse GPU path (cuSolverRf) segfaults in
#     cusolverRfBatchAnalyze on the laptop (WSL2, CUDA 12.6, sm_75), in its
#     own example too (BUILD.md, "GPU"): Z, Zw and Zg then fail and are
#     logged as FAILED; Zd and Zdg do not use it.
#  3. Accuracy, first M = min(N, --tight-m) states, each code against a tight
#     run of its own model (README.md, common ground 4):
#       C, A     <pools>/<mech>_<batch>_tight<M>.bin, else make_reference at
#                its defaults (rtol 1e-12), frozen rho and cp over dt
#       Z*       zerork_batch on the CPU, sparse, rtol 1e-12, atol 1e-16
#                (--tight-ranks P: mpirun -np P), rho and cp following the
#                state, and Zero-RK's constants (README.md)
#     in units of the base working tolerances (whatever the run's rtol),
#     compare_batch --csv. The two tight
#     runs against each other go to model.csv: the model difference, once.
# With --fatehi-pools, the same for the Fatehi replays (Solid-gas-88, the
# run's tolerances; Zero-RK reads --fatehi-ck's CHEMKIN files), or for any
# other real dataset at those tolerances: --fatehi-label names its mechanism
# (the laminar-flame snapshots of docs/flames.md, sge_zrk_gpu.sh MODE=flames).
#
# Tolerances: rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K (synthetic batches) and
# rtol 1.19e-5, atol 1e-10 (Fatehi), as speedup_bench.sh. Zero-RK has one
# atol for every variable: atol_Y, so its T is held 1e-6 tighter than
# cuSMOKE's (rtol |T| dominates both: 1e-4 K at 1000 K).
# Times: C and A, the test's wall time (setup, transfers and integration; the
# mechanism upload too); Zero-RK, the solve call alone (transfers, per-group
# CVODE setup, integration; not the mechanism load). CUDA_MODULE_LOADING=EAGER.
#
# Options:
#   --pools DIR            pools and cuSMOKE tight references (required)
#   --kinetics DIR         mechanism folders <DIR>/<mech>/{kinetics-compiled,
#                          kinetics.CKI,thermo.TMD} (default <repo>/tests/kinetics)
#   --mechs "m:Nmax ..."   (default below: speedup_bench.sh's)
#   --sizes "N ..."        (default "100 300 1000 3000 10000 30000 100000")
#   --batches "b ..."      (default "ignition burning mixed")
#   --methods "M ..."      (default "C A Z Zw Zd")
#   --rtol-factors "f ..." (default "1")
#   --a-max "m:N ..."      largest N for A per mechanism (default: Nmax, but
#                          3000 on CRECK 621, as the speedup run)
#   --zd-max "m:N ..."     largest N for Zd per mechanism (default: Nmax)
#   --group-max G          Zero-RK's n_reactors_max for Z, Zw (default 2048,
#                          its options-file default)
#   --zd-group-max "m:G ..."  n_reactors_max of Zd per mechanism (default
#                          --group-max; the dense J and its LU take several
#                          n^2 doubles per reactor of a group: about 3 MB each
#                          on CRECK 621)
#   --group-sweep "G ..."  (default none)
#   --sweep-solvers "S ..."  sparse and/or dense (default "sparse")
#   --threshold X          Zero-RK's preconditioner_threshold (default: the
#                          driver's, 6.4e-5)
#   --tight-m "m:M ..."    (default 1000, but 500 on CRECK 368 and 200 on
#                          CRECK 621: the speedup run's tight references)
#   --tight-ranks P        MPI ranks of Zero-RK's tight runs (default 1)
#   --mpirun CMD           (default "mpirun --bind-to none")
#   --fatehi-pools "name ..."  pools <pools>/<label>_<name>_pool.bin
#   --fatehi-label L       the mechanism label of those pools, in the pool names,
#                          the CSVs and --tight-m (default Solid-gas-88)
#   --fatehi-mech DIR      cuSMOKE's kinetics folder of that mechanism
#   --fatehi-ck "CKI:THERMO"   its CHEMKIN files, for Zero-RK
#   --gpu-reps R (default 3) --rep-below S (default 20) --zrk-reps R (default 3)
#   --timeout S            per run (default 7200)
#   --out DIR              (default bench/results/zrk_gpu_<host>_<date>)
#   --keep 1               keep every run's end states
#
# Writes <out>/times.csv (mechanism,batch,n,method,rep,seconds,steps_med,
# steps_max: speedup_bench.sh's columns), <out>/accuracy.csv (mechanism,batch,
# n,method,states,err_med,err_p99,err_max,over1), <out>/model.csv, per-state
# CSVs in <out>/states/, <out>/log.txt. Summary: analyze_gpu.py <out>.
set -uo pipefail

build=${1:?usage: $0 <cusmoke-build> <zerork_batch> [options]}
zrk=${2:?usage: $0 <cusmoke-build> <zerork_batch> [options]}
shift 2
pools=""
kinetics=""
mechs="hydrogen:100000 gri30:100000 creck2003_c1c3_ht_114:30000 creck2003_tot_ht_368:10000 creck2003_tot_ht_lt_soot_nox_621:10000"
sizes="100 300 1000 3000 10000 30000 100000"
batches="ignition burning mixed"
methods="C A Z Zw Zd"
rtol_factors="1"
a_max="creck2003_tot_ht_lt_soot_nox_621:3000"
zd_max=""
zd_group_max=""
group_max=2048
group_sweep=""
sweep_solvers="sparse"
threshold=""
tight_m="creck2003_tot_ht_368:500 creck2003_tot_ht_lt_soot_nox_621:200"
tight_ranks=1
mpirun_cmd="mpirun --bind-to none"
fatehi_pools=""
fatehi_mech=""
fatehi_ck=""
fatehi_label=Solid-gas-88
gpu_reps=3
rep_below=20
zrk_reps=3
timeout_s=7200
out=""
keep=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --pools) pools="$2"; shift 2 ;;
    --kinetics) kinetics="$2"; shift 2 ;;
    --mechs) mechs="$2"; shift 2 ;;
    --sizes) sizes="$2"; shift 2 ;;
    --batches) batches="$2"; shift 2 ;;
    --methods) methods="$2"; shift 2 ;;
    --rtol-factors) rtol_factors="$2"; shift 2 ;;
    --a-max) a_max="$2"; shift 2 ;;
    --zd-max) zd_max="$2"; shift 2 ;;
    --group-max) group_max="$2"; shift 2 ;;
    --zd-group-max) zd_group_max="$2"; shift 2 ;;
    --group-sweep) group_sweep="$2"; shift 2 ;;
    --sweep-solvers) sweep_solvers="$2"; shift 2 ;;
    --threshold) threshold="$2"; shift 2 ;;
    --tight-m) tight_m="$2"; shift 2 ;;
    --tight-ranks) tight_ranks="$2"; shift 2 ;;
    --mpirun) mpirun_cmd="$2"; shift 2 ;;
    --fatehi-pools) fatehi_pools="$2"; shift 2 ;;
    --fatehi-mech) fatehi_mech="$2"; shift 2 ;;
    --fatehi-ck) fatehi_ck="$2"; shift 2 ;;
    --fatehi-label) fatehi_label="$2"; shift 2 ;;
    --gpu-reps) gpu_reps="$2"; shift 2 ;;
    --rep-below) rep_below="$2"; shift 2 ;;
    --zrk-reps) zrk_reps="$2"; shift 2 ;;
    --timeout) timeout_s="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --keep) keep="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=$(cd "$build" && pwd)
kinetics=${kinetics:-$root/tests/kinetics}
[[ -n "$pools" ]] || { echo "--pools DIR is required (speedup_bench.sh's data folder, or an empty one)"; exit 2; }
mkdir -p "$pools"
pools=$(cd "$pools" && pwd)
[[ -z "$out" ]] && out=$root/bench/results/zrk_gpu_$(hostname -s)_$(date +%Y%m%d-%H%M)
mkdir -p "$out/states" "$out/data" "$out/zlog"
for e in make_reference test_rosw_batch test_cvode_batch compare_batch; do
  [[ -x $build/$e ]] || { echo "no $build/$e"; exit 1; }
done
[[ -x $zrk ]] || { echo "no $zrk"; exit 1; }
if [[ -n "$fatehi_pools" && ( ! -f "$fatehi_mech/kinetics.xml" || "$fatehi_ck" != *:* ) ]]; then
  echo "--fatehi-pools needs --fatehi-mech <kinetics folder> and --fatehi-ck <CKI>:<thermo>"; exit 1
fi

export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"   # make_reference, if it has to run
TS=(--rtol 1e-7 --atol-Y 1e-12 --atol-T 1e-6)
TF=(--rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10)
thr=()
[[ -n "$threshold" ]] && thr=(--threshold "$threshold")

log=$out/log.txt
times=$out/times.csv
acc=$out/accuracy.csv
model=$out/model.csv
[[ -f $times ]] || echo "mechanism,batch,n,method,rep,seconds,steps_med,steps_max" > "$times"
[[ -f $acc ]] || echo "mechanism,batch,n,method,states,err_med,err_p99,err_max,over1" > "$acc"
[[ -f $model ]] || echo "mechanism,batch,states,err_med,err_p99,err_max,over1" > "$model"
{
  echo "# zerork_gpu_bench $(date -Iseconds) on $(hostname -s)"
  echo "# cuSMOKE build $build, tree $(git -C "$root" rev-parse --short HEAD 2>/dev/null)$(git -C "$root" diff --quiet 2>/dev/null || echo ' (modified)')"
  echo "# zerork_batch $zrk"
  echo "# pools $pools; kinetics $kinetics"
  echo "# mechs $mechs; sizes $sizes; batches $batches; methods $methods; rtol factors $rtol_factors; a-max ${a_max:-Nmax}; zd-max ${zd_max:-Nmax}"
  echo "# group-max $group_max; zd-group-max ${zd_group_max:-same}; group-sweep ${group_sweep:-none} ($sweep_solvers); threshold ${threshold:-driver default}; tight-m ${tight_m:-1000}, ranks $tight_ranks"
  echo "# gpu-reps $gpu_reps below $rep_below s; zrk-reps $zrk_reps; CUDA_MODULE_LOADING=$CUDA_MODULE_LOADING"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/# GPU /'
  lscpu 2>/dev/null | command grep -E "Model name" | sed 's/^/# CPU /'
  command grep -E "CMAKE_BUILD_TYPE:" "$build/CMakeCache.txt" | sed 's/^/# /'
} | tee -a "$log"

lookup() {  # lookup "m:v m:v" key default
  local kv
  for kv in $1; do [[ ${kv%%:*} == "$2" ]] && { echo "${kv#*:}"; return; }; done
  echo "$3"
}
has() { [[ " $methods " == *" $1 "* ]]; }
run() {  # run <label> cmd... : output in $o, exit code in $rc, all into the log
  local label=$1; shift
  echo "=== $label  [$(date +%H:%M:%S)]" >> "$log"
  o=$(timeout "$timeout_s" "$@" < /dev/null 2>&1); rc=$?
  echo "$o" >> "$log"
  if [[ $rc != 0 ]]; then
    echo "$label: FAILED (exit $rc$([[ $rc == 124 ]] && echo ', timeout'))" | tee -a "$log"
    return 1
  fi
  if echo "$o" | command grep -q "^WARNING"; then
    echo "$label: $(echo "$o" | command grep "^WARNING")" | tee -a "$log"
  fi
}
gpu_t() { echo "$o" | command grep -oE "[0-9.]+ s wall" | head -1 | command grep -oE "[0-9.]+"; }
zrk_ts() { echo "$o" | command grep -E "^solve times \[s\]:" | cut -d: -f2; }
steps_of() {  # median,max steps per state of a dataset, via compare_batch against itself
  "$build/compare_batch" "$1" "$1" 2>/dev/null | command grep -oE "result [0-9]+ / [0-9]+" | awk '{print $2","$4}'
}
accuracy() {  # accuracy <tight> <res> <k> <csv-prefix> <state-csv> <tolerances...>
  local tight=$1 res=$2 k=$3 prefix=$4 scsv=$5; shift 5
  local c
  c=$("$build/compare_batch" "$tight" "$res" --states "$k" "$@" --csv "$scsv" 2>&1)
  echo "=== accuracy $prefix" >> "$log"; echo "$c" >> "$log"
  echo "$prefix,$k,$(echo "$c" | awk '$1 == "all" {print $3","$4","$5","$7}')"
}

# zrun <label> <in> <res> <ck> <thermo> <method> <mech> <batch> <n> <tol-args...> -- <zerork_batch options...>
zrun() {
  local label=$1 in=$2 res=$3 ck=$4 th=$5 m=$6 mech=$7 batch=$8 n=$9; shift 9
  local zt=() r t st
  while [[ $1 != -- ]]; do zt+=("$1"); shift; done
  shift
  mkdir -p "$out/zlog/$m"
  run "$label" "$zrk" "$in" "$ck" "$th" "$res" "${zt[@]}" --gpu 1 --group-min 1 --repeat "$zrk_reps" \
      "${thr[@]}" --log-dir "$out/zlog/$m" "$@" || return 1
  st=$(steps_of "$res")
  r=0
  for t in $(zrk_ts); do
    r=$(( r + 1 ))
    echo "$mech,$batch,$n,$m,$r,$t,$( (( r == 1 )) && echo "$st" || echo ,)" >> "$times"
    printf "%-34s %-16s n=%-6s %-8s %9.3f s  r%d\n" "$mech" "$batch" "$n" "$m" "$t" "$r"
  done
}

# bench <mech> <kinetics> <ck> <thermo> <pool> <nmax> <M> <source> <batch> <zrk-tol...> -- <tolerances...>
bench() {
  local mech=$1 kin=$2 ck=$3 th=$4 pool=$5 nmax=$6 M=$7 src=$8 batch=$9; shift 9
  local zt=() tol ns=() n m r t res in amax zdmax
  while [[ $1 != -- ]]; do zt+=("$1"); shift; done
  shift
  tol=("$@")
  amax=$(lookup "$a_max" "$mech" "$nmax")
  zdmax=$(lookup "$zd_max" "$mech" "$nmax")
  if [[ ! -f $pool ]]; then
    if [[ $src == gen ]]; then
      run "$mech $batch pool n=$nmax" "$build/make_reference" "$kin" "$batch" "$pool" --n "$nmax" \
          "${tol[@]}" --unconstrained 1 || return
    else
      echo "no pool $pool" | tee -a "$log"; return
    fi
  fi
  local have
  have=$(head -c 100000 "$pool" | command grep -aoE "^n [0-9]+" | awk '{print $2}')
  (( have < nmax )) && nmax=$have
  for n in $sizes; do (( n < nmax )) && ns+=("$n"); done
  ns+=("$nmax")
  for n in "${ns[@]}"; do
    in=$out/data/${mech}_${batch}_${n}_in.bin
    python3 "$here/dataset_head.py" "$pool" "$in" "$n" || { echo "dataset_head failed on $pool" | tee -a "$log"; continue; }
    local f sfx rtol_run zt_run
    for f in $rtol_factors; do
      sfx=""
      [[ $f == 1 ]] || sfx="_x$f"
      rtol_run=("${tol[@]}")
      rtol_run[1]=$(awk -v r="${tol[1]}" -v f="$f" 'BEGIN{printf "%.8g", r * f}')
      zt_run=("${zt[@]}")
      zt_run[1]=${rtol_run[1]}
      for m in C A; do
        has $m || continue
        [[ $m == A ]] && (( n > amax )) && continue
        res=$out/data/${mech}_${batch}_${n}_${m}${sfx}.bin
        for (( r = 1; r <= gpu_reps; r++ )); do
          local extra=()
          (( r == 1 )) && extra=(--out "$res")
          if [[ $m == C ]]; then
            run "$mech $batch $m$sfx n=$n r$r" "$build/test_rosw_batch" "$kin" "$in" "${rtol_run[@]}" \
                --twin 0 --max 1e300 "${extra[@]}" || break
          else
            run "$mech $batch $m$sfx n=$n r$r" "$build/test_cvode_batch" "$kin" "$in" "${rtol_run[@]}" \
                --max 1e300 "${extra[@]}" || break
          fi
          t=$(gpu_t)
          echo "$mech,$batch,$n,$m$sfx,$r,$t,$( (( r == 1 )) && steps_of "$res" || echo ,)" >> "$times"
          printf "%-34s %-16s n=%-6s %-8s %9.3f s  r%d\n" "$mech" "$batch" "$n" "$m$sfx" "$t" "$r"
          awk -v t="$t" -v b="$rep_below" 'BEGIN{exit !(t >= b)}' && break
        done
      done
      local zg=(--group-max "$group_max")
      has Z && zrun "$mech $batch Z$sfx n=$n" "$in" "$out/data/${mech}_${batch}_${n}_Z${sfx}.bin" "$ck" "$th" Z$sfx \
                    "$mech" "$batch" "$n" "${zt_run[@]}" -- "${zg[@]}" --sort 1 --warm 0
      has Zw && zrun "$mech $batch Zw$sfx n=$n" "$in" "$out/data/${mech}_${batch}_${n}_Zw${sfx}.bin" "$ck" "$th" Zw$sfx \
                     "$mech" "$batch" "$n" "${zt_run[@]}" -- "${zg[@]}" --sort 1 --warm 1
      if has Zd && (( n <= zdmax )); then
        zrun "$mech $batch Zd$sfx n=$n" "$in" "$out/data/${mech}_${batch}_${n}_Zd${sfx}.bin" "$ck" "$th" Zd$sfx \
             "$mech" "$batch" "$n" "${zt_run[@]}" -- --group-max "$(lookup "$zd_group_max" "$mech" "$group_max")" \
             --sort 1 --warm 0 --solver dense --analytic 1
      fi
    done
    if [[ $n == "$nmax" ]]; then
      local g s sv zm
      for sv in $sweep_solvers; do
        zm=Zg
        [[ $sv == dense ]] && zm=Zdg
        for g in $group_sweep; do
          for s in 0 1; do
            zrun "$mech $batch $zm${g}s$s n=$n" "$in" "$out/data/${mech}_${batch}_${n}_$zm${g}s$s.bin" \
                 "$ck" "$th" "$zm${g}s$s" "$mech" "$batch" "$n" "${zt[@]}" -- --group-max "$g" --sort "$s" \
                 --warm 1 --solver "$sv" --analytic 1
          done
        done
      done
    fi
  done

  # Accuracy: each code against a tight run of its own model, first M states.
  (( M > nmax )) && M=$nmax
  local tight_c=$pools/${mech}_${batch}_tight${M}.bin
  if [[ ! -f $tight_c ]]; then
    tight_c=$out/data/${mech}_${batch}_tight${M}.bin
    [[ -f $tight_c ]] || run "$mech $batch cuSMOKE tight M=$M" "$build/make_reference" "$kin" \
        --from "$pool" "$tight_c" --n "$M" || return
  fi
  local tight_z=$out/data/${mech}_${batch}_zrk_tight${M}.bin
  if [[ ! -f $tight_z ]]; then
    in=$out/data/${mech}_${batch}_${M}_tin.bin
    python3 "$here/dataset_head.py" "$pool" "$in" "$M"
    local launch=()
    (( tight_ranks > 1 )) && launch=($mpirun_cmd -np "$tight_ranks")
    mkdir -p "$out/zlog/tight"
    run "$mech $batch Zero-RK tight M=$M" "${launch[@]}" "$zrk" "$in" "$ck" "$th" "$tight_z" \
        --gpu 0 --rtol 1e-12 --atol 1e-16 "${thr[@]}" --log-dir "$out/zlog/tight" || return
    rm -f "$in"
    echo "$mech $batch: Zero-RK tight reference of $M states, $(zrk_ts | awk '{print $1}') s" | tee -a "$log"
  fi
  accuracy "$tight_c" "$tight_z" "$M" "$mech,$batch" "$out/states/${mech}_${batch}_model.csv" \
           "${tol[@]}" >> "$model"
  for n in "${ns[@]}"; do
    local k=$(( n < M ? n : M ))
    for res in "$out/data/${mech}_${batch}_${n}_"*.bin; do
      [[ -f $res ]] || continue
      m=${res##*_${n}_}; m=${m%.bin}
      [[ $m == in || $m == tin ]] && continue
      local tight=$tight_c
      [[ $m == Z* ]] && tight=$tight_z
      accuracy "$tight" "$res" "$k" "$mech,$batch,$n,$m" "$out/states/${mech}_${batch}_${n}_${m}.csv" \
               "${tol[@]}" >> "$acc"
      [[ $keep == 1 ]] || rm -f "$res"
    done
    rm -f "$out/data/${mech}_${batch}_${n}_in.bin"
  done
}

for mn in $mechs; do
  mech=${mn%%:*}
  nmax=${mn#*:}
  kin=$kinetics/$mech/kinetics-compiled
  ckd=$kinetics/$mech
  [[ -f $kin/kinetics.xml ]] || { echo "no $kin/kinetics.xml, $mech skipped" | tee -a "$log"; continue; }
  M=$(lookup "$tight_m" "$mech" 1000)
  for b in $batches; do
    bench "$mech" "$kin" "$ckd/kinetics.CKI" "$ckd/thermo.TMD" "$pools/${mech}_${b}_pool.bin" "$nmax" "$M" \
          gen "$b" --rtol 1e-7 --atol 1e-12 -- "${TS[@]}"
  done
  echo "MECH_DONE $mech $(date -Iseconds)" | tee -a "$log"
done
for name in $fatehi_pools; do
  pool=$pools/${fatehi_label}_${name}_pool.bin
  n=$(head -c 100000 "$pool" 2>/dev/null | command grep -aoE "^n [0-9]+" | awk '{print $2}')
  [[ -n "$n" ]] || { echo "cannot read n from $pool" | tee -a "$log"; continue; }
  bench "$fatehi_label" "$fatehi_mech" "${fatehi_ck%%:*}" "${fatehi_ck#*:}" "$pool" "$n" \
        "$(lookup "$tight_m" "$fatehi_label" 1000)" from "$name" --rtol 1.1920929e-5 --atol 1e-10 -- "${TF[@]}"
  echo "FATEHI_DONE $name $(date -Iseconds)" | tee -a "$log"
done
echo "# done $(date -Iseconds)" | tee -a "$log"
