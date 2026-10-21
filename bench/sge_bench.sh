#!/bin/bash
# SGE job for bench/run_bench.sh on part of a shared GPU node. Submit from the
# repository root:
#   mkdir -p bench/results && qsub bench/sge_bench.sh [extra bench_kinetics options...]
# The CPU baseline runs on the job's slots only; the CSV records the thread
# count, and the serial column (CPU1) does not depend on it.
#$ -N cusmoke_bench
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o bench/results/sge_$JOB_ID.out
#$ -l h_rt=02:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2  # GPU nodes of acch2.q
#$ -pe smp 16            # SITE: PE name (qconf -spl); 16 threads for the CPU baseline
#$ -binding linear:16    # pin the job to 16 cores of its own (same number as -pe)
cd "${SGE_O_WORKDIR:-$PWD}"

# --- environment: what an interactive shell gets from set-gcc-13.2 ----------
# Job shells are non-interactive: aliases and .bashrc functions are not loaded.
# Sourced before `set -u`, which many .bashrc files do not survive. If your
# .bashrc returns early for non-interactive shells, replace these two lines
# with what `type set-gcc-13.2` prints.
shopt -s expand_aliases
source ~/.bashrc
set-gcc-13.2
set -euo pipefail

# --- preflight: fail in seconds, not after the queue wait plus a long run ----
bench=build/bench_kinetics
if [[ ! -x "$bench" ]]; then
  echo "no $bench in $PWD: qsub from the repository root" >&2
  exit 1
fi
if ldd "$bench" | grep "not found"; then
  echo "missing shared libraries (see above): fix the environment section" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
echo "host $(hostname -s), slots ${NSLOTS:-?}, cores in affinity mask $(nproc)"

# Other processes on the GPU slow the kernel and make its timings meaningless.
others="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
if [[ -n "$others" ]]; then
  echo "WARNING: the GPU is in use by other processes; GPU timings will be off:"
  echo "$others"
fi

export OMP_NUM_THREADS="${NSLOTS:-$(nproc)}"
# OMP_PLACES=cores (run_bench.sh) pins threads to the first cores of the
# affinity mask. Without SGE binding the mask is the whole node, and those
# cores may belong to other jobs: then do not pin at all.
if (( $(nproc) > OMP_NUM_THREADS )); then
  echo "WARNING: no core binding (mask $(nproc) > $OMP_NUM_THREADS threads); OpenMP pinning off"
  export OMP_PROC_BIND=false
fi

if [[ $# -eq 0 ]]; then
  set -- --n 64,256,1024,4096,16384,65536,262144
fi
bench/run_bench.sh build "$@"
