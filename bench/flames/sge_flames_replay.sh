#!/bin/bash
# A30 replay of the laminar-flame snapshots (docs/flames.md): replay.sh on
# every dataset in datasets/ (built with make_datasets.sh on the laptop), CPU
# CVODE on the job's 16 EPYC cores (OpenMP pinned), options C and A on the
# A30, three runs of each GPU side. Copy cases.txt, replay.sh and this
# script next to datasets/ and submit from there: qsub sge_flames_replay.sh
#$ -N flames_replay
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o replay_$JOB_ID.out
#$ -l h_rt=01:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2
#$ -pe smp 16
#$ -binding linear:16
cd "${SGE_O_WORKDIR:-$PWD}"
shopt -s expand_aliases
source ~/.bashrc
set-gcc-13.2
set -uo pipefail

B=${CUSMOKE_BUILD:-/global-scratch/bulk_pool/rcaraccio/gpu/cuSMOKE/build}
export KINETICS_ROOT=$HOME/OpenSMOKEppInterface/kinetics
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "host $(hostname -s), slots ${NSLOTS:-?}, build $B ($(ls -l --time-style=+%F_%R $B/test_rosw_batch | awk '{print $6}'))"
export OMP_PROC_BIND=close OMP_PLACES=cores
./replay.sh "$B" datasets "replay_${JOB_ID:-local}.csv" "${NSLOTS:-16}" 3
echo "done $(date -Iseconds)"
