#!/bin/bash
# SGE job: Phase 2 premixed-flame timing pass on the A30 (docs/premixed-flame.md).
# Submit from the cuSMOKE repository root (build/ with test_capi_sources and libcusmoke_c.so):
#   qsub bench/flame/sge_flame_timing.sh <flame-exe> [case ...]
#   qsub -v RUNS="cpu split-cpu split-gpu" -l h_rt=24:00:00 bench/flame/sge_flame_timing.sh <flame-exe> creck2003_tot_ht_368
# <flame-exe>: OpenSMOKE++'s PremixedLaminarFlame1D built with OPENSMOKE_USE_CUSMOKE
# (branch cusmoke-flame), license.dat next to it. RUNS as bench/flame/timing_pass.sh
# (default here: all six configurations). Results in bench/results/flame_a30_<job>/:
# node.txt (node, GPU and its other processes before and after), capi_sources.txt
# (the C API against OpenSMOKE++ on this GPU, first), the runs, timing.txt/.csv.
# The flame is serial: 1 slot (a 16-slot request starved for a day on acch2.q,
# whose slots are taken one at a time by single-core jobs; job 671157).
# Long runs (CRECK 368/621): qsub -l h_rt=120:00:00 ...; pin a GPU job to a node
# (-l h=node-c-1) to keep two GPU jobs off the same A30.
#$ -N cusmoke_flame
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o bench/results/sge_flame_$JOB_ID.out
#$ -l h_rt=06:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2  # GPU nodes of acch2.q
#$ -pe smp 1
#$ -binding linear:1
cd "${SGE_O_WORKDIR:-$PWD}"
set -uo pipefail

# Environment of the cuSMOKE build (gcc 13.2 runtime)
source /global-scratch/bulk_pool/rcaraccio/gpu/flame_env.sh

exe=$1; shift
[[ -x $exe && -f $(dirname "$exe")/license.dat ]] || { echo "no $exe or no license.dat next to it" >&2; exit 1; }
[[ -x build/test_capi_sources ]] || { echo "no build/test_capi_sources: qsub from the repository root" >&2; exit 1; }
out=bench/results/flame_a30_${JOB_ID:-local}
mkdir -p "$out"

node_state() {
  echo "== $1: $(date -Is)"
  hostname
  lscpu | command grep "Model name"
  uptime
  nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
}
node_state start > "$out/node.txt" 2>&1

# The rates on this GPU first: a wrong GPU result makes the timings meaningless.
# A case is a folder of bench/flame/; its mechanism is the @KineticsFolder of its
# input.dic (several cases may share one mechanism).
kinetics_of() {
  local dir=bench/flame/$1 kin
  kin=$(sed -n 's/^\s*@KineticsFolder\s\+\([^;]*\);.*/\1/p' "$dir/input.dic" | head -1)
  (cd "$dir" && realpath "$kin")
}
for m in $(printf "%s\n" hydrogen gri30 creck2003_c1c3_ht_114 "$@" | awk '!seen[$0]++'); do
  kin=$(kinetics_of "$m") || { echo "no kinetics folder for case $m" >&2; exit 1; }
  build/test_capi_sources "$kin" >> "$out/capi_sources.txt" 2>&1 \
    || { echo "capi_sources $m FAILED" | tee -a "$out/capi_sources.txt"; exit 1; }
done

RUNS="${RUNS:-cpu gpu-warp gpu-thread split-cpu split-gpu split-gpujac}" \
  bench/flame/timing_pass.sh "$exe" "$out" "$@" < /dev/null

node_state end >> "$out/node.txt" 2>&1
python3 bench/flame/summarize.py "$out" --csv "$out/timing.csv" > "$out/timing.txt"
cat "$out/timing.txt"
