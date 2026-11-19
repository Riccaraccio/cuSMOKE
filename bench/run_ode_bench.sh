#!/usr/bin/env bash
# Batch-reactor integration over dt, GPU vs CPU (M3.5, M3.6): option A on the
# GPU (cvode_batch with the direct sparse LU; SPGMR on request) and option C
# (rosw_batch, a Rosenbrock-W integrator per state) against serial CVODE per
# state on the CPU (make_reference, OpenMP over states), on the same RHS, at
# the same tolerances, CPU and option A both without the Y_k >= 0 constraint
# (or both with it: --nonnegative 1; option C has no constraint). One CSV per
# run in bench/results/.
#
#   bench/run_ode_bench.sh [build-dir] [--mech "hydrogen gri30"]
#                          [--batches "cold ignition burning mixed"]
#                          [--n "200 1000"] [--cpu1 1] [--rtol 1e-7]
#                          [--spgmr 1] [--nonnegative 1] [--rosw 1]
#                          [--rosw-age "1 20"] [--gpu-reps 2] [--cvode-lanes "32 0"]
#
# For each mechanism, batch and size:
#   1. make_reference builds the batch (docs/reference.md) and integrates it on
#      all CPU threads at --rtol (atol 1e-12 on Y, 1e-6 K on T, as
#      CvodeTolerances): the CPU time, and the dataset the GPU runs on.
#   2. With --cpu1 1 (default), the same states again on one thread; and
#      (unless --nonnegative 1) again on all threads with Y >= 0, the CPU's
#      best setup (cpu_cvode_nonneg).
#   3. test_cvode_batch (the direct LU; with --spgmr 1 also SPGMR, slow) on
#      those states: the GPU time, and its error against the CPU end states in
#      tolerance units (same tolerances: an agreement check, not an accuracy
#      reference). --cvode-lanes: the direct LU's kernels, once per value
#      (CvodeDirectLu::lanes): 32 (default) WarpBatch, rows gpu_lu; 0 the
#      thread-per-state kernels, rows gpu_lu_thread; 8 or 16, rows gpu_lu_l8,
#      gpu_lu_l16. Before 2026-11-18 the gpu_lu rows were thread-per-state.
#   4. With --rosw 1 (default), test_rosw_batch (option C, --twin 0) on the
#      same states: its wall time, the slowest state's accepted steps in the
#      steps column, and its error against the CPU end states as in 3. With
#      --rosw-age, once per jacobian age (rows gpu_rosw for age 1,
#      gpu_rosw_a<K> otherwise).
# --gpu-reps R runs every GPU measurement (3 and 4) R times: the first as
# above, the others as rows <method>_r2 .. _rR (a node whose runs pick up
# noise: bench/README.md; the plots read the first rows only).
# Times: CPU = make_reference's "integration" (the integration loop only).
# GPU = test_cvode_batch's and test_rosw_batch's wall time, which also
# includes setup (CVODE's, the device allocations) and the host<->device
# transfers: the comparison is conservative for the GPU.
# Threads: OMP_NUM_THREADS (default: all); pinned like run_bench.sh.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
build="$root/build"
if [[ $# -gt 0 && "$1" != --* ]]; then build="$1"; shift; fi
mechs="hydrogen gri30"
batches="cold ignition burning mixed"
sizes="200 1000"
cpu1=1
rtol=1e-7
spgmr=0
nonneg=0
rosw=1
rosw_ages="1"
gpu_reps=1
cvode_lanes="32"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mech) mechs="$2"; shift 2 ;;
    --batches) batches="$2"; shift 2 ;;
    --n) sizes="$2"; shift 2 ;;
    --cpu1) cpu1="$2"; shift 2 ;;
    --rtol) rtol="$2"; shift 2 ;;
    --spgmr) spgmr="$2"; shift 2 ;;
    --nonnegative) nonneg="$2"; shift 2 ;;
    --rosw) rosw="$2"; shift 2 ;;
    --rosw-age) rosw_ages="$2"; shift 2 ;;
    --gpu-reps) gpu_reps="$2"; shift 2 ;;
    --cvode-lanes) cvode_lanes="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
exes="make_reference test_cvode_batch"; [[ "$rosw" == 1 ]] && exes="$exes test_rosw_batch"
for exe in $exes; do
  [[ -x "$build/$exe" ]] || { echo "no $build/$exe: configure with SUNDIALS and build" >&2; exit 1; }
done

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
# Load every CUDA module when the context is created, before the timed
# region, instead of at a kernel's first use inside it: lazy loading (CUDA
# 12's default) put 15 to 186 ms per process into the A30 walls (job 652750,
# bench/README.md, "Nsight Systems on the A30"); a solver that stays in one
# process pays it once. Since 2026-11-19; earlier results include it.
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"
threads="${OMP_NUM_THREADS:-$(nproc)}"
host="$(hostname -s)"
stamp="$(date +%Y%m%d-%H%M)"
out="$root/bench/results"
data="$out/ode_data_${stamp}"
mkdir -p "$out" "$data"
csv="$out/ode_${host}_${stamp}.csv"
log="$out/ode_${host}_${stamp}.log"
tols=(--rtol "$rtol" --atol-Y 1e-12 --atol-T 1e-6)
if [[ "$nonneg" == 1 ]]; then cpu_c=(); gpu_c=(--nonnegative 1); cstr="Y >= 0"
else cpu_c=(--unconstrained 1); gpu_c=(); cstr="no Y >= 0 constraint"; fi

{
  echo "# $(date -Iseconds) on $host, rtol $rtol, atol_Y 1e-12, atol_T 1e-6 K, $cstr"
  echo "# OMP threads $threads, OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core" || true
  grep -E "CMAKE_BUILD_TYPE:" "$build/CMakeCache.txt" || true
} | tee "$log"
echo "mechanism,batch,n,integrator,threads,seconds,steps,max_err_vs_cpu" > "$csv"

cpu_time() { grep -oE "integration [0-9.]+ s" | grep -oE "[0-9.]+"; }

# make_reference at bench tolerances. Its element-drift check (1e-10) is meant
# for the tight reference and can fail at rtol 1e-7 (2e-10 measured): that
# exit status is accepted when the dataset was written and the time printed.
cpu_run() {
  local out_file="$1"; shift
  local o rc=0
  o=$("$build/make_reference" "$@" 2>&1) || rc=$?
  echo "$o" >> "$log"
  if [[ ! -s "$out_file" ]] || ! echo "$o" | grep -q "integration [0-9.]* s"; then
    echo "make_reference failed (exit $rc), see $log" >&2
    exit 1
  fi
  [[ $rc -ne 0 ]] && echo "  (make_reference: $(echo "$o" | grep -oE "element drift max [0-9.e+-]+") at bench tolerances)" >&2
  echo "$o" | cpu_time
}

for mech in $mechs; do
  dir="$root/tests/kinetics/$mech/kinetics-compiled"
  [[ -f "$dir/kinetics.xml" ]] || { echo "skip $mech: not preprocessed" | tee -a "$log"; continue; }
  for batch in $batches; do
    for n in $sizes; do
      ds="$data/${mech}_${batch}_${n}.bin"
      t=$(cpu_run "$ds" "$dir" "$batch" "$ds" --n "$n" --threads "$threads" "${tols[@]}" \
            "${cpu_c[@]}") || exit 1
      echo "$mech,$batch,$n,cpu_cvode,$threads,$t,," >> "$csv"
      echo "$mech $batch n=$n: CPU $threads threads ${t} s"
      if [[ "$cpu1" == 1 ]]; then
        rm -f "$data/tmp.bin"
        t=$(cpu_run "$data/tmp.bin" "$dir" --from "$ds" "$data/tmp.bin" --threads 1 "${tols[@]}" \
              "${cpu_c[@]}") || exit 1
        echo "$mech,$batch,$n,cpu_cvode,1,$t,," >> "$csv"
        echo "$mech $batch n=$n: CPU 1 thread ${t} s"
      fi
      if [[ "$nonneg" != 1 ]]; then
        # The CPU's best setup: CPU CVODE takes fewer steps with Y >= 0, the
        # GPU LU does not need it (bench/README.md).
        rm -f "$data/tmp.bin"
        t=$(cpu_run "$data/tmp.bin" "$dir" --from "$ds" "$data/tmp.bin" --threads "$threads" \
              "${tols[@]}") || exit 1
        echo "$mech,$batch,$n,cpu_cvode_nonneg,$threads,$t,," >> "$csv"
        echo "$mech $batch n=$n: CPU $threads threads with Y >= 0 ${t} s"
      fi
      for r in $(seq 1 "$gpu_reps"); do
        sfx=""; [[ "$r" -gt 1 ]] && sfx="_r$r"
        for run in $(for l in $cvode_lanes; do echo "lu:$l"; done) \
                   $([[ "$spgmr" == 1 ]] && echo "spgmr:0"); do
          solver=${run%%:*}; lanes=${run#*:}
          name="$solver"
          if [[ "$solver" == lu ]]; then
            case "$lanes" in 32) ;; 0) name="lu_thread" ;; *) name="lu_l$lanes" ;; esac
          fi
          o=$("$build/test_cvode_batch" "$dir" "$ds" --solver "$solver" --lanes "$lanes" \
                --max 1e300 "${tols[@]}" "${gpu_c[@]}" 2>&1) || { echo "$o" >> "$log"; echo "$mech $batch n=$n: GPU $name failed" | tee -a "$log"; continue; }
          echo "$o" >> "$log"
          t=$(echo "$o" | grep -oE "[0-9.]+ s wall" | grep -oE "[0-9.]+")
          st=$(echo "$o" | grep -oE "steps [0-9]+" | head -1 | grep -oE "[0-9]+")
          e=$(echo "$o" | awk '$1 == "all" {print $5}')
          echo "$mech,$batch,$n,gpu_$name$sfx,,$t,$st,$e" >> "$csv"
          echo "$mech $batch n=$n: GPU $name$sfx ${t} s, $st steps, max err ${e} tol units vs CPU"
        done
        [[ "$rosw" == 1 ]] || continue
        for age in $rosw_ages; do
          name="gpu_rosw"; [[ "$age" != 1 ]] && name="gpu_rosw_a$age"
          o=$("$build/test_rosw_batch" "$dir" "$ds" --twin 0 --max 1e300 --jacobian-age "$age" \
                "${tols[@]}" 2>&1 < /dev/null) ||
            { echo "$o" >> "$log"; echo "$mech $batch n=$n: GPU $name failed" | tee -a "$log"; continue; }
          echo "$o" >> "$log"
          t=$(echo "$o" | grep -oE "[0-9.]+ s wall" | grep -oE "[0-9.]+")
          st=$(echo "$o" | grep -oE "per state median [0-9]+ max [0-9]+" | awk '{print $6}')
          e=$(echo "$o" | awk '$1 == "all" {print $5}')
          echo "$mech,$batch,$n,$name$sfx,,$t,$st,$e" >> "$csv"
          echo "$mech $batch n=$n: GPU ${name#gpu_}$sfx ${t} s, slowest state $st steps, max err ${e} tol units vs CPU"
        done
      done
    done
  done
done
rm -f "$data/tmp.bin"
echo "wrote $csv"
# Plots of this run (bench/plot_ode_bench.py). Not fatal: a node without
# matplotlib/pandas keeps the CSV, to plot elsewhere (several CSVs merge).
python3 "$root/bench/plot_ode_bench.py" "$csv" ||
  echo "plots skipped: run bench/plot_ode_bench.py $csv where matplotlib and pandas are installed"
