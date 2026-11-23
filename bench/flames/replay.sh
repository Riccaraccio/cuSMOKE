#!/bin/bash
# Replay the laminar-flame datasets (make_datasets.sh) on the CPU and the GPU
# (docs/flames.md): for each <datasets>/<case>.bin, CPU CVODE
# (make_reference --from, Y >= 0, T threads), option C (test_rosw_batch
# --twin 0, defaults: warp per state, Jacobian age 20) and option A
# (test_cvode_batch, defaults: direct LU, warp kernels), at the tolerances of
# the run's stiff solver. Each GPU side runs R times; the CSV keeps the
# fastest. Times are the programs' own wall times (CPU: the integration;
# GPU: the whole call with allocation and transfers).
#
#   bench/flames/replay.sh <build> <datasets-dir> <out.csv> [threads] [reps] [case...]
#
# Mechanisms: ${KINETICS_ROOT:-$OPENSMOKE_INTERFACE/kinetics}/<mechanism>/kinetics.
set -uo pipefail
B=${1:?build dir}; D=${2:?datasets dir}; CSV=${3:?out csv}; TH=${4:-4}; REPS=${5:-2}
shift $(( $# < 5 ? $# : 5 ))
HERE=$(cd "$(dirname "$0")" && pwd)
KROOT=${KINETICS_ROOT:-${OPENSMOKE_INTERFACE:?set OPENSMOKE_INTERFACE or KINETICS_ROOT}/kinetics}
TOL=(--rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10)
export CUDA_MODULE_LOADING=EAGER   # lazy module loading out of the timed region
export OMP_NUM_THREADS=$TH
for exe in make_reference test_rosw_batch test_cvode_batch; do
  [[ -x $B/$exe ]] || { echo "no $B/$exe"; exit 1; }
done
tmp=$(mktemp -d "${TMPDIR:-/tmp}/flames.XXXXXX"); trap 'rm -rf "$tmp"' EXIT
echo "case,states,ns,dt_half,cpu_threads,cpu_s,cpu_steps_med,cpu_steps_max,C_s,C_steps_med,C_steps_max,A_s,A_batch_steps" > "$CSV"
best() { sort -g | head -1; }
command grep -v '^#' "$HERE/cases.txt" | while read -r name mech t dt src; do
  [[ -z $name ]] && continue
  if (( $# )) && ! [[ " $* " == *" $name "* ]]; then continue; fi
  ds=$D/$name.bin
  [[ -f $ds ]] || { echo "$name: no $ds, skipped"; continue; }
  K=$KROOT/$mech/kinetics
  echo "=== $name"
  "$B/make_reference" "$K" --from "$ds" "$tmp/cpu.bin" --threads "$TH" "${TOL[@]}" \
    > "$tmp/cpu.log" 2>&1
  command grep -E "integration|unknown|drift" "$tmp/cpu.log"
  : > "$tmp/C.log"; : > "$tmp/A.log"
  for ((r = 1; r <= REPS; ++r)); do
    "$B/test_rosw_batch" "$K" "$ds" --twin 0 --max 1e300 "${TOL[@]}" < /dev/null 2>&1 |
      command grep -E "states, ns =|s wall|device work|^  all" | sed "s/^/C$r /" | tee -a "$tmp/C.log"
  done
  for ((r = 1; r <= REPS; ++r)); do
    "$B/test_cvode_batch" "$K" "$ds" --max 1e300 "${TOL[@]}" < /dev/null 2>&1 |
      command grep -E "s wall|  steps [0-9]|^  all" | sed "s/^/A$r /" | tee -a "$tmp/A.log"
  done
  hdr=$(command grep -m1 "states, ns =" "$tmp/C.log")
  n=$(sed -E "s/.* ([0-9]+) states, ns = .*/\1/" <<< "$hdr")
  ns=$(sed -E 's/.*ns = ([0-9]+).*/\1/' <<< "$hdr")
  dth=$(sed -E 's/.*dt = ([0-9.eE+-]+) s.*/\1/' <<< "$hdr")
  cpu=$(sed -nE 's/.*integration ([0-9.eE+-]+) s.*/\1/p' "$tmp/cpu.log" | head -1)
  read -r smed smax < <(awk '$1=="unknown"||$1=="all"{print $(NF-1), $NF; exit}' "$tmp/cpu.log")
  c=$(sed -nE 's/.*rosw_batch: ([0-9.eE+-]+) s wall.*/\1/p' "$tmp/C.log" | best)
  read -r cmed cmax < <(sed -nE 's/.*median ([0-9]+) max ([0-9]+).*/\1 \2/p' "$tmp/C.log" | head -1)
  a=$(sed -nE 's/.*cvode_batch: ([0-9.eE+-]+) s wall.*/\1/p' "$tmp/A.log" | best)
  ast=$(sed -nE 's/.* steps ([0-9]+), RHS.*/\1/p' "$tmp/A.log" | head -1)
  echo "$name,$n,$ns,$dth,$TH,$cpu,$smed,$smax,$c,$cmed,$cmax,$a,$ast" | tee -a "$CSV"
done
