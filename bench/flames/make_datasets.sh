#!/bin/bash
# Turn the exported cells of the laminar-flame snapshots into cuSMOKE
# datasets (docs/flames.md): make_reference --cells over dt/2 of each case
# of cases.txt, at the tolerances of the run's stiff solver. The CPU CVODE
# integration it runs gives the reference end states (y1) and the CPU time.
#
#   bench/flames/make_datasets.sh <build> <cells-dir> <out-dir> [threads] [case...]
#
# Mechanisms: $OPENSMOKE_INTERFACE/kinetics/<mechanism>/kinetics (the run's
# own preprocessed folder). The cells of <case> are <cells-dir>/<case>.cells.
set -euo pipefail
B=${1:?build dir}; C=${2:?cells dir}; O=${3:?out dir}; TH=${4:-4}
shift $(( $# < 4 ? $# : 4 ))
HERE=$(cd "$(dirname "$0")" && pwd)
KROOT=${OPENSMOKE_INTERFACE:?set OPENSMOKE_INTERFACE}/kinetics
TOL=(--rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10)
mkdir -p "$O"
command grep -v '^#' "$HERE/cases.txt" | while read -r name mech t dt src; do
  [[ -z $name ]] && continue
  if (( $# )) && ! [[ " $* " == *" $name "* ]]; then continue; fi
  cells=$C/$name.cells
  [[ -f $cells ]] || { echo "$name: no $cells, skipped"; continue; }
  half=$(awk -v d="$dt" 'BEGIN { printf "%.10g", d/2 }')
  echo "=== $name ($mech, t = $t, dt/2 = $half s)"
  "$B/make_reference" "$KROOT/$mech/kinetics" --cells "$cells" "$O/$name.bin" \
    --dt "$half" --threads "$TH" "${TOL[@]}" 2>&1 | command grep -vE '^ *$' ||
    echo "$name: make_reference exit ${PIPESTATUS[0]} (its element-drift check, meant for the" \
         "tight reference, fails at the run's tolerances: the dataset is still written)"
  [[ -f $O/$name.bin ]] || { echo "$name: no dataset written"; exit 1; }
done
