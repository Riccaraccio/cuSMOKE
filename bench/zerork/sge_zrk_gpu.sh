#!/bin/bash
# SGE job: pair 3 of bench/zerork/PLAN.md on the A30. Zero-RK's GPU path
# against cuSMOKE's options C and A (zerork_gpu_bench.sh), on the pools of the
# M3.8 speedup curve (job 664416), so the states are those of docs/speedup.md.
#
#   qsub bench/zerork/sge_zrk_gpu.sh                      (from $R/tools, see below)
#   qsub -v MODE=accuracy bench/zerork/sge_zrk_gpu.sh
#   qsub -v MODE=curve,MECHS="hydrogen:100000",BATCHES=ignition bench/zerork/sge_zrk_gpu.sh
#
# MODE=curve (default): every N of the speedup curve at the working rtol,
#   methods C A Z Zw Zd, and the n_reactors_max sweep at Nmax.
# MODE=accuracy: error against time, one N per mechanism (ACC_SIZES), rtol
#   factors 1, 0.1, 0.01 for every method.
#
# Expects (BUILD.md, "GPU, cluster"), with R=/global-scratch/flash_pool/rcaraccio/zerork:
#   $R/gpu                         Zero-RK with ENABLE_GPU, sm_80 (build_zerork_gpu.sh)
#   $R/tools/{bench/zerork,tests}  copies of this folder and tests/batch_dataset.h
#   $R/tools/build-gpu/zerork_batch  the driver, built against $R/gpu
#   $G/cuSMOKE/build               cuSMOKE with SUNDIALS (C, A, make_reference, compare_batch)
#   $G/cuSMOKE/tests/kinetics      the mechanisms (CRECK 368/621 preprocessed there)
#   $G/cuSMOKE/bench/results/speedup_664416/data   the pools and tight references
#   ~/OpenSMOKEppInterface/kinetics/biomass/Solid-gas-88  the Fatehi mechanism
#                                  (kinetics/ for cuSMOKE, kinetics.gas and
#                                  thermo.tdc for Zero-RK); FATEHI="" skips it
#$ -N zrk_gpu
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o /global-scratch/flash_pool/rcaraccio/zerork/results/sge_zrk_gpu_$JOB_ID.out
#$ -l h_rt=24:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2
#$ -pe smp 16
#$ -binding linear:16
set -uo pipefail
# No core files: a crashing run could write them into the 10 GiB flash_pool
# quota (job 665603 died when that quota filled up). The quota is printed below.
ulimit -c 0

R=/global-scratch/flash_pool/rcaraccio/zerork
G=/global-scratch/bulk_pool/rcaraccio/gpu
MODE=${MODE:-curve}
MECHS=${MECHS:-"hydrogen:100000 gri30:100000 creck2003_c1c3_ht_114:30000 creck2003_tot_ht_368:10000 creck2003_tot_ht_lt_soot_nox_621:10000"}
BATCHES=${BATCHES:-"ignition burning mixed"}
SIZES=${SIZES:-"100 300 1000 3000 10000 30000 100000"}
ACC_SIZES=${ACC_SIZES:-"hydrogen:10000 gri30:10000 creck2003_c1c3_ht_114:10000 creck2003_tot_ht_368:3000 creck2003_tot_ht_lt_soot_nox_621:1000"}
# MAGMA's dense J and LU: several n^2 doubles per reactor of a group (3 MB at
# n = 622): smaller groups for Zd on the large mechanisms (24 GB on the A30).
ZD_GROUPS=${ZD_GROUPS:-"creck2003_tot_ht_368:1024 creck2003_tot_ht_lt_soot_nox_621:512"}
GROUP_SWEEP=${GROUP_SWEEP:-"256 1024 4096 16384"}
FATEHI=${FATEHI-"replay-134065-1 replay-134065-2"}
# Zero-RK's sparse GPU solver (Z, Zw, the sparse sweep) segfaults in cuSolverRf
# with CUDA 12.6, on the A30 too (job 665603; BUILD.md, "GPU"): left out by
# default. METHODS="C A Z Zw Zd" SWEEP_SOLVERS="sparse dense" puts it back.
METHODS=${METHODS:-"C A Zd"}
SWEEP_SOLVERS=${SWEEP_SOLVERS:-"dense"}
SG=$HOME/OpenSMOKEppInterface/kinetics/biomass/Solid-gas-88

# --- environment: build_zerork_gpu.sh ---------------------------------------
source "$R/tools/bench/zerork/cluster_env.sh"
CUDA=/software/chimica2/tools/cuda/cuda-12.6
export PATH=$CUDA/bin:$PATH LD_LIBRARY_PATH=$CUDA/lib64:$LD_LIBRARY_PATH
unset NVCC_PREPEND_FLAGS
export OMP_NUM_THREADS=${NSLOTS:-16} OMP_PROC_BIND=close OMP_PLACES=cores

ZB=$R/tools/build-gpu/zerork_batch
B=$G/cuSMOKE/build
for exe in "$ZB" "$B/make_reference" "$B/test_rosw_batch" "$B/test_cvode_batch" "$B/compare_batch"; do
  [[ -x $exe ]] || { echo "no $exe" >&2; exit 1; }
  if ldd "$exe" | command grep "not found"; then echo "missing libraries for $exe" >&2; exit 1; fi
done
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm --format=csv,noheader
echo "host $(hostname -s), slots ${NSLOTS:-?}, cores $(nproc), $(date -Iseconds), mode $MODE"
echo "flash_pool quota (used, hard): $(beegfs-ctl --getquota --uid "$(id -u)" 2>/dev/null | sed -n '/flash pool/,$p' | command grep "$(id -un)")"
others="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
[[ -n "$others" ]] && echo "WARNING: the GPU is in use by other processes; GPU timings will be off: $others"

out=$R/results/zrk_gpu_${MODE}_${JOB_ID:-local}
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm --format=csv,noheader \
  -lms 10000 > "$out/gpu.log" 2>&1 &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT

common=(--pools "$G/cuSMOKE/bench/results/speedup_664416/data" --kinetics "$G/cuSMOKE/tests/kinetics"
        --batches "$BATCHES" --methods "$METHODS" --zd-group-max "$ZD_GROUPS" --tight-ranks 16 --out "$out")
fatehi=()
[[ -n $FATEHI ]] && fatehi=(--fatehi-pools "$FATEHI" --fatehi-mech "$SG/kinetics"
                            --fatehi-ck "$SG/kinetics.gas:$SG/thermo.tdc")
if [[ $MODE == curve ]]; then
  "$R/tools/bench/zerork/zerork_gpu_bench.sh" "$B" "$ZB" "${common[@]}" --mechs "$MECHS" --sizes "$SIZES" \
    --group-sweep "$GROUP_SWEEP" --sweep-solvers "$SWEEP_SOLVERS" "${fatehi[@]}"
elif [[ $MODE == accuracy ]]; then
  for mn in $ACC_SIZES; do
    m=${mn%%:*}
    [[ " $MECHS " == *" $m:"* ]] || continue
    "$R/tools/bench/zerork/zerork_gpu_bench.sh" "$B" "$ZB" "${common[@]}" --mechs "$mn" --sizes "${mn#*:}" \
      --rtol-factors "1 0.1 0.01"
  done
  # The Fatehi halves at their full size (8071 cells for 134065-1).
  [[ -n $FATEHI ]] && "$R/tools/bench/zerork/zerork_gpu_bench.sh" "$B" "$ZB" "${common[@]}" --mechs "" \
    --sizes "" --rtol-factors "1 0.1 0.01" "${fatehi[@]}"
else
  echo "MODE is curve or accuracy" >&2; exit 2
fi
python3 "$R/tools/bench/zerork/analyze_gpu.py" "$out" > "$out/summary.txt" 2>&1
echo "summary in $out/summary.txt"
