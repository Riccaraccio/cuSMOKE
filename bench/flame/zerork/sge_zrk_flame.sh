#!/bin/bash
# SGE job: Zero-RK's premixed flame speed from scratch (run_zrk_flame.py) on an
# A30 node's CPU, the CPU of the OpenSMOKE++ flame timings (docs/premixed-flame.md).
# Serial (default) or MPI: give NP and the same number of slots.
#   qsub -N zrkfl621_s bench/flame/zerork/sge_zrk_flame.sh
#   qsub -N zrkfl621_p16 -pe smp 16 -binding linear:16 -v NP=16 bench/flame/zerork/sge_zrk_flame.sh
# Submit from the cuSMOKE repository root. MECH (a tests/kinetics folder) and
# FUEL default to the CRECK 621 n-heptane flame (bench/flame/creck2003_tot_ht_lt_soot_nox_621).
# Results in $RESULTS/zrk_flame_<job>/: node.txt, run.out, the run directory
# (timings.csv: one line per solver call; log_<k>, flame_speeds, the final grid and data).
#$ -N zrk_flame
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o /global-scratch/bulk_pool/rcaraccio/gpu/zerork-flame/sge_zrk_flame_$JOB_ID.out
#$ -l h_rt=240:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2
#$ -pe smp 1
#$ -binding linear:1
cd "${SGE_O_WORKDIR:-$PWD}"
set -uo pipefail

NP=${NP:-1}
MECH=${MECH:-tests/kinetics/creck2003_tot_ht_lt_soot_nox_621}
FUEL=${FUEL:-NC7H16}
ZRK=${ZRK:-/global-scratch/flash_pool/rcaraccio/zerork/cpu}
RESULTS=${RESULTS:-/global-scratch/bulk_pool/rcaraccio/gpu/zerork-flame}
PY=${PY:-$HOME/miniforge3/envs/pyoomph/bin/python3}   # system python3 has no numpy
# Zero-RK's MPI steady solver calls MPI_Abort on any KINSOL error, so the
# pseudo-unsteady loop cannot halve its step as the serial build does: this one
# is built with premixed_mpi_no_abort.patch (only that handler changes).
STEADY_MPI=${STEADY_MPI:-/global-scratch/flash_pool/rcaraccio/zerork/flamefix/premixed_steady_flame_solver_mpi.x}
out=$RESULTS/zrk_flame_${JOB_ID:-local}
mkdir -p "$out"

# Environment of the Zero-RK build (bench/zerork/cluster_env.sh on worktree-zerork-plan)
GCC=/software/chimica2/tools/gcc/gcc-13.2.0
GCC14=/software/chimica2/tools/gcc/gcc-14.2.0
OMPI=/software/chimica2/libraries/openmpi/openmpi-4.1.8-gcc-12.5.0
export PATH=$OMPI/bin:$GCC/bin:$PATH
export LD_LIBRARY_PATH=$GCC14/lib64:$GCC/lib64:$OMPI/lib:$ZRK/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ZERORK_CI_MPI_ARGS="--bind-to none"   # inserted by Zero-RK's driver after mpirun -n NP

node_state() {
  echo "== $1: $(date -Is)"
  hostname
  lscpu | command grep "Model name"
  uptime
  echo "slots ${NSLOTS:-?}, NP $NP, cores bound $(nproc) ($(command grep Cpus_allowed_list /proc/self/status | cut -f2))"
}
node_state start > "$out/node.txt" 2>&1
[[ ${NSLOTS:-$NP} -ge $NP ]] || { echo "NP $NP > slots $NSLOTS: qsub -pe smp $NP" | tee -a "$out/node.txt"; exit 1; }

"$PY" -u bench/flame/zerork/run_zrk_flame.py --zerork "$ZRK" --mech "$MECH" --fuel "$FUEL" \
  --np "$NP" --steady-mpi "$STEADY_MPI" --out "$out/run" > "$out/run.out" 2>&1
rc=$?
node_state end >> "$out/node.txt" 2>&1
cat "$out/run.out"
exit $rc
