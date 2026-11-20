#!/bin/bash
# SGE job for bench/speedup_bench.sh (M3.8 speedup curve) on an A30 node.
# Needs a build with SUNDIALS and the preprocessed mechanisms (the two large
# CRECK outputs are git-ignored: regenerate them on the cluster). Submit from
# the repository root:
#   qsub bench/sge_speedup.sh [speedup_bench.sh options...]
# Without options, the M3.8 run (bench/README.md, "Speedup curve (M3.8)"):
# H2/CO and GRI 3.0 to 100,000 states, CRECK 114 to 30,000, CRECK 368 and 621
# to 10,000 (option A on CRECK 621 to 3000: its J and LU for every state),
# ignition, burning and mixed; and the Fatehi halves 134065-1 and 134065-2.
# Estimated 4 to 5 h from earlier A30 jobs (CPU and GPU times linear in N).
#$ -N cusmoke_speedup
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o bench/results/sge_speedup_$JOB_ID.out
#$ -l h_rt=12:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2  # GPU nodes of acch2.q
#$ -pe smp 16            # 16 threads for the CPU baseline
#$ -binding linear:16    # pin the job to 16 cores of its own
cd "${SGE_O_WORKDIR:-$PWD}"

# --- environment: as bench/sge_ode_bench.sh ---------------------------------
shopt -s expand_aliases
source ~/.bashrc
set-gcc-13.2
set -uo pipefail
unalias grep 2>/dev/null || true

for exe in build/make_reference build/test_cvode_batch build/test_rosw_batch build/compare_batch; do
  if [[ ! -x "$exe" ]]; then
    echo "no $exe in $PWD: configure with -DCUSMOKE_USE_SUNDIALS=ON, build, qsub from the repository root" >&2
    exit 1
  fi
  if ldd "$exe" | command grep "not found"; then
    echo "missing shared libraries for $exe (see above): fix the environment section" >&2
    exit 1
  fi
done
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm --format=csv,noheader
echo "host $(hostname -s), slots ${NSLOTS:-?}, cores in affinity mask $(nproc), $(date -Iseconds)"
others="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
[[ -n "$others" ]] && echo "WARNING: the GPU is in use by other processes; GPU timings will be off: $others"
export OMP_NUM_THREADS="${NSLOTS:-$(nproc)}"

out=bench/results/speedup_${JOB_ID:-local}
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm --format=csv,noheader \
  -lms 10000 > "$out/gpu.log" 2>&1 &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT

G=/global-scratch/bulk_pool/rcaraccio/gpu
if [[ $# -gt 0 ]]; then
  bench/speedup_bench.sh build --out "$out" "$@"
else
  bench/speedup_bench.sh build --out "$out" \
    --a-max "creck2003_tot_ht_lt_soot_nox_621:3000" \
    --tight-m "creck2003_tot_ht_368:500 creck2003_tot_ht_lt_soot_nox_621:200" \
    --fatehi "$G/ode-ab/datasets/replay-134065-1.bin $G/ode-ab/datasets/replay-134065-2.bin" \
    --fatehi-mech "$HOME/OpenSMOKEppInterface/kinetics/biomass/Solid-gas-88/kinetics"
fi
