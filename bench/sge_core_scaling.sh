#!/bin/bash
# SGE job for bench/core_scaling.sh: CPU strong scaling on the pools of a
# speedup run (bench/sge_speedup.sh), on a whole A30 node (2 x 96 cores), so
# the one-socket runs share the node with nothing. The GPU is idle: its times
# are the speedup run's. Submit from the repository root:
#   qsub bench/sge_core_scaling.sh [speedup run dir, default bench/results/speedup_664416]
# Estimated 2.5 to 3 h for job 664416's pools (from its 16-thread times).
#$ -N cusmoke_scaling
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o bench/results/sge_core_scaling_$JOB_ID.out
#$ -l h_rt=6:00:00
#$ -q acch2.q
#$ -l h=node-c-2         # the node of the speedup run
#$ -pe smp 192           # the whole node
#$ -binding linear:192
cd "${SGE_O_WORKDIR:-$PWD}"

shopt -s expand_aliases
source ~/.bashrc
set-gcc-13.2
set -uo pipefail
unalias grep 2>/dev/null || true

run=${1:-bench/results/speedup_664416}
exe=build/make_reference
[[ -x $exe ]] || { echo "no $exe in $PWD" >&2; exit 1; }
if ldd "$exe" | command grep "not found"; then echo "missing shared libraries for $exe" >&2; exit 1; fi
echo "host $(hostname -s), slots ${NSLOTS:-?}, cores in affinity mask $(nproc), $(date -Iseconds)"

# Cheap workloads first, so a partial run already has most of them.
pools=()
for p in Solid-gas-88_replay-134065-1 Solid-gas-88_replay-134065-2 \
         hydrogen_mixed hydrogen_burning hydrogen_ignition gri30_mixed gri30_ignition gri30_burning \
         creck2003_c1c3_ht_114_mixed creck2003_c1c3_ht_114_ignition creck2003_c1c3_ht_114_burning \
         creck2003_tot_ht_368_mixed creck2003_tot_ht_368_ignition creck2003_tot_ht_368_burning \
         creck2003_tot_ht_lt_soot_nox_621_mixed creck2003_tot_ht_lt_soot_nox_621_ignition \
         creck2003_tot_ht_lt_soot_nox_621_burning; do
  f=$run/data/${p}_pool.bin
  [[ -f $f ]] && pools+=("$f") || echo "no $f"
done
out=bench/results/scaling_${JOB_ID:-local}
mkdir -p "$out"
TMPDIR=$out bench/core_scaling.sh build "$out" \
  --fatehi-mech "$HOME/OpenSMOKEppInterface/kinetics/biomass/Solid-gas-88/kinetics" "${pools[@]}"
