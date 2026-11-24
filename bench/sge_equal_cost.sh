#!/bin/bash
# SGE job: the CPU side of a speedup run (bench/sge_speedup.sh) again, on the
# cores of the EPYC 9684X that cost as much as the A30 (default 30: launch
# list prices, docs/speedup.md, "Core- and cost-equivalent speedup"), at
# every N of the run, with bench/core_scaling.sh. The GPU times stay the
# speedup run's; bench/plot_speedup.py --cpu-times draws the curves against
# this baseline. One socket is reserved, so the threads share no cache or
# memory controller with other jobs. Submit from the repository root:
#   qsub bench/sge_equal_cost.sh [speedup run dir] [cores]
# Estimated 40 min for job 664416 at 30 cores.
#$ -N cusmoke_equalcost
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o bench/results/sge_equal_cost_$JOB_ID.out
#$ -l h_rt=4:00:00
#$ -q acch2.q
#$ -l h=node-c-2         # the node of the speedup run
#$ -pe smp 96            # one socket
#$ -binding linear:96
cd "${SGE_O_WORKDIR:-$PWD}"

shopt -s expand_aliases
source ~/.bashrc
set-gcc-13.2
set -uo pipefail
unalias grep 2>/dev/null || true

run=${1:-bench/results/speedup_664416}
cores=${2:-30}
[[ -x build/make_reference ]] || { echo "no build/make_reference in $PWD" >&2; exit 1; }
echo "host $(hostname -s), slots ${NSLOTS:-?}, cores in affinity mask $(nproc), $(date -Iseconds)"
out=bench/results/equalcost_${JOB_ID:-local}
mkdir -p "$out"
sizes="100 300 1000 3000 10000 30000 100000"
for pool in "$run"/data/*_pool.bin; do
  n=$(head -c 4000 "$pool" | command grep -aoE "^n [0-9]+" | awk '{print $2}')
  for N in $( (printf "%s\n" $sizes; echo "$n") | sort -nu ); do
    (( N > n )) && continue
    TMPDIR=$out bench/core_scaling.sh build "$out" --threads "$cores" --n "$N" \
      --fatehi-mech "$HOME/OpenSMOKEppInterface/kinetics/biomass/Solid-gas-88/kinetics" "$pool"
  done
done
