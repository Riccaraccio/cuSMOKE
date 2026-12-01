#!/bin/bash
# M3.9 deliverable: an ignition-delay map on the GPU (cusmoke_batchreactor,
# option C) against OpenSMOKE++'s BatchReactor on the same reactors:
# fuel/air at constant pressure, T0 evenly spaced, at each pressure and
# equivalence ratio. cuSMOKE runs the whole map in one input (@Pressures,
# @EquivalenceRatios); OpenSMOKE++ one input per (phi, P) with a temperature
# parametric analysis (its temperature-pressure sweep needs lists of the same
# length). Both use OpenSMOKE++'s ignition delay analyzer. docs/batchreactor.md.
#
#   bench/ignition_map.sh <build-dir> [options]
#
# Options (defaults): --mech gri30, --fuel CH4, --phis "0.5 1 2",
# --pressures "1 10 40" (atm), --T-min 1100, --T-max 1700, --n 13 (T0 points),
# --end-time 0.5 (s), --rtol 1e-7, --atol 1e-12, --dT-max 5, --species OH,
# --properties frozen|variable (cusmoke_batchreactor's rho and cp; default
# frozen: per interval), --opensmoke <OpenSMOKEpp_BatchReactor.sh> (default
# ~/OpenSMOKEppSolvers/build/OpenSMOKEpp_BatchReactor.sh; "none" skips it),
# --out DIR (default bench/results/ignition_map_<host>_<date>).
# Then: bench/plot_ignition_map.py <out> (comparison table and figure).
set -uo pipefail

build=${1:?usage: $0 <build-dir> [options]}
shift
mech=gri30 fuel=CH4 phis="0.5 1 2" pressures="1 10 40" tmin=1100 tmax=1700 n=13 tend=0.5
rtol=1e-7 atol=1e-12 dTmax=5 species=OH props=frozen
osm=$HOME/OpenSMOKEppSolvers/build/OpenSMOKEpp_BatchReactor.sh
out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mech) mech="$2" ;; --fuel) fuel="$2" ;; --phis) phis="$2" ;; --pressures) pressures="$2" ;;
    --T-min) tmin="$2" ;; --T-max) tmax="$2" ;; --n) n="$2" ;; --end-time) tend="$2" ;;
    --rtol) rtol="$2" ;; --atol) atol="$2" ;; --dT-max) dTmax="$2" ;; --species) species="$2" ;;
    --opensmoke) osm="$2" ;; --out) out="$2" ;; --properties) props="$2" ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift 2
done
root=$(cd "$(dirname "$0")/.." && pwd)
kin=$root/tests/kinetics/$mech/kinetics-compiled
[[ -z "$out" ]] && out=$root/bench/results/ignition_map_$(hostname -s)_$(date +%Y%m%d-%H%M)
mkdir -p "$out"
out=$(cd "$out" && pwd)
[[ -x $build/cusmoke_batchreactor ]] || { echo "no $build/cusmoke_batchreactor"; exit 1; }
[[ -f $kin/kinetics.xml ]] || { echo "no $kin/kinetics.xml"; exit 1; }
first_phi=${phis%% *}
first_p=${pressures%% *}

# input <file> <phi> <P atm> <output folder> <extra main-dictionary lines>
input() {
  cat > "$1" <<EOF
Dictionary BatchReactor
{
    @KineticsFolder      $kin;
    @Type                NonIsothermal-ConstantPressure;
    @InitialStatus       initial-mixture;
    @EndTime             $tend s;
    @OdeParameters       ode-parameters;
    @ParametricAnalysis  parametric-analysis;
    @IgnitionDelayTimes  idts;
    @Options             output-options;
$5
}
Dictionary initial-mixture
{
    @Temperature           $tmin K;
    @Pressure              $3 atm;
    @EquivalenceRatio      $2;
    @FuelMoleFractions     $fuel 1;
    @OxidizerMoleFractions O2 0.21 N2 0.79;
}
Dictionary ode-parameters
{
    @OdeSolver          OpenSMOKE;
    @AbsoluteTolerance  $atol;
    @RelativeTolerance  $rtol;
}
Dictionary parametric-analysis
{
    @Type             temperature;
    @NumberOfPoints   $n;
    @MinimumValue     $tmin K;
    @MaximumValue     $tmax K;
    @NumberOfThreads  1;
}
Dictionary idts
{
    @Temperature          true;
    @Pressure             false;
    @Species              $species;
    @TemperatureIncrease  400 K;
}
Dictionary output-options
{
    @OutputFolder      $4;
    @StepsFile         1000000;
    @StepsVideo        1000000;
    @VerboseASCIIFile  false;
    @VerboseVideo      false;
}
EOF
}

{
  echo "# ignition map: $mech, $fuel/air, phi $phis, P $pressures atm, T0 $tmin..$tmax K ($n points),"
  echo "# end time $tend s, rtol $rtol, atol $atol, dT-max $dTmax K, $props rho and cp; $(date -Iseconds), $(hostname -s)"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/# GPU /'
  echo "# tree $(git -C "$root" rev-parse --short HEAD 2>/dev/null)$(git -C "$root" diff --quiet 2>/dev/null || echo +dirty)"
} > "$out/log.txt"

# --- cuSMOKE: the whole map, one input -------------------------------------
input "$out/cusmoke.dic" "$first_phi" "$first_p" "$out/cusmoke" \
  "    @EquivalenceRatios   $phis;
    @Pressures           $pressures atm;"
t0=$(date +%s.%N)
CUDA_MODULE_LOADING=EAGER "$build/cusmoke_batchreactor" --input "$out/cusmoke.dic" --dT-max "$dTmax" \
  --properties "$props" < /dev/null > "$out/cusmoke.log" 2>&1
rc=$?
t1=$(date +%s.%N)
cat "$out/cusmoke.log" | command grep -E "^  " >> "$out/log.txt"
echo "cusmoke wall $(echo "$t1 - $t0" | bc -l) s (exit $rc)" | tee -a "$out/log.txt"

# --- OpenSMOKE++: one input per (phi, P) -----------------------------------
if [[ $osm != none ]]; then
  [[ -x $osm ]] || { echo "no $osm"; exit 1; }
  t0=$(date +%s.%N)
  for phi in $phis; do
    for p in $pressures; do
      d=$out/opensmoke/phi${phi}_P${p}
      mkdir -p "$d"
      input "$d/input.dic" "$phi" "$p" "Output" ""
      (cd "$d" && "$osm" --input input.dic < /dev/null > run.log 2>&1)
      if [[ $? != 0 ]] || command grep -q "Fatal error" "$d/run.log"; then
        echo "OpenSMOKE++ failed in $d (run.log)"; exit 1
      fi
    done
  done
  t1=$(date +%s.%N)
  echo "opensmoke wall $(echo "$t1 - $t0" | bc -l) s (1 thread)" | tee -a "$out/log.txt"
fi
echo "results in $out; next: bench/plot_ignition_map.py $out"
