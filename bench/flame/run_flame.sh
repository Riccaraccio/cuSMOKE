#!/usr/bin/env bash
# Run one premixed-flame case with OpenSMOKE++'s PremixedLaminarFlame1D and keep
# its output, log and wall time under <results>/<case>/<tag>/.
#
#   bench/flame/run_flame.sh <flame-exe> <case-dir> <results-dir> <tag> [extra input lines]
#
# Extra input lines go into the PremixedLaminarFlame1D dictionary, after
# @Type, e.g. "@cuSMOKE true;" "@cuSMOKECheck 50;".
#
# <case-dir> holds input.dic (bench/flame/<mech>/). The run happens in a copy of
# it inside <results-dir>, so relative paths in input.dic must be valid from
# there: run_flame.sh rewrites @KineticsFolder to an absolute path first.
# The license.dat next to <flame-exe> must exist (OpenSMOKE++ checks it).
set -euo pipefail

exe=$(realpath "$1"); case_dir=$(realpath "$2"); results=$3; tag=$4
shift 4
extra=("$@")

[[ -x $exe ]] || { echo "not executable: $exe" >&2; exit 1; }
[[ -f $case_dir/input.dic ]] || { echo "no input.dic in $case_dir" >&2; exit 1; }
[[ -f $(dirname "$exe")/license.dat ]] || { echo "no license.dat next to $exe" >&2; exit 1; }

name=$(basename "$case_dir")
run=$(realpath -m "$results/$name/$tag")
rm -rf "$run"; mkdir -p "$run"

# Absolute kinetics folder, so the copy runs from anywhere.
kin=$(sed -n 's/^\s*@KineticsFolder\s\+\([^;]*\);.*/\1/p' "$case_dir/input.dic" | head -1)
kin_abs=$(cd "$case_dir" && realpath "$kin")
sed "s|^\(\s*@KineticsFolder\s\+\)[^;]*;|\1$kin_abs;|" "$case_dir/input.dic" > "$run/input.dic"
for line in ${extra[@]+"${extra[@]}"}; do
  sed -i "0,/^\s*@Type\s/{/^\s*@Type\s/a\\	$line
}" "$run/input.dic"
done

cd "$run"
{
  echo "exe:     $exe"
  echo "case:    $case_dir"
  echo "host:    $(hostname)"
  echo "cpu:     $(lscpu | sed -n 's/^Model name:\s*//p' | head -1)"
  echo "date:    $(date -Is)"
  echo "extra:   ${extra[*]+"${extra[*]}"}"
  echo "threads: OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset} MKL_NUM_THREADS=${MKL_NUM_THREADS:-unset}"
} > run.info

start=$(date +%s.%N)
set +e
"$exe" --input input.dic > run.log 2>&1
status=$?
set -e
end=$(date +%s.%N)
wall=$(echo "$end - $start" | bc)
echo "status:  $status" >> run.info
echo "wall_s:  $wall" >> run.info

echo "$name/$tag: status $status, wall $wall s ($run)"
exit $status
