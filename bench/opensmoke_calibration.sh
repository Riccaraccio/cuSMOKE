#!/bin/bash
# M3.8 calibration of the CPU baseline: make_reference (serial CVODE per
# state, the baseline of bench/speedup_bench.sh) against OpenSMOKE++'s own
# BatchReactor parametric analysis (OpenSMOKEppSolvers
# src/batchreactor/BatchReactor.cpp:874, its OpenSMOKE BDF solver) on the
# same states: a fresh fuel/air mixture at T0 evenly spaced over a range,
# constant pressure, integrated over dt at the same tolerances, one thread
# each. Shows whether the baseline is a fair one. The physics differ slightly:
# make_reference freezes rho and cp over dt (the chemistry step of a CFD
# code), OpenSMOKE++ updates them; the end temperatures are compared.
#
#   bench/opensmoke_calibration.sh <build-dir> [options]
#
# Options (defaults): --mech gri30, --n 1000, --dt 1e-3, --T-min 1000,
# --T-max 1600, --phi 1, --fuel CH4, --rtol 1e-7, --solver OpenSMOKE (the
# BatchReactor's @OdeSolver), --opensmoke <OpenSMOKEpp_BatchReactor.sh>
# (default ~/OpenSMOKEppSolvers/build/OpenSMOKEpp_BatchReactor.sh),
# --out DIR (default bench/results/calibration_<host>_<date>).
# Tolerances: make_reference rtol, atol_Y 1e-12, atol_T 1e-6 K; OpenSMOKE++
# has one atol for every variable, 1e-12. Writes <out>/summary.txt.
set -uo pipefail

build=${1:?usage: $0 <build-dir> [options]}
shift
mech=gri30 n=1000 dt=1e-3 tmin=1000 tmax=1600 phi=1 fuel=CH4 rtol=1e-7 solver=OpenSMOKE
osm=$HOME/OpenSMOKEppSolvers/build/OpenSMOKEpp_BatchReactor.sh
out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mech) mech="$2" ;; --n) n="$2" ;; --dt) dt="$2" ;; --T-min) tmin="$2" ;;
    --T-max) tmax="$2" ;; --phi) phi="$2" ;; --fuel) fuel="$2" ;; --rtol) rtol="$2" ;;
    --solver) solver="$2" ;; --opensmoke) osm="$2" ;; --out) out="$2" ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift 2
done
root=$(cd "$(dirname "$0")/.." && pwd)
kin=$root/tests/kinetics/$mech/kinetics-compiled
[[ -z "$out" ]] && out=$root/bench/results/calibration_$(hostname -s)_$(date +%Y%m%d-%H%M)
mkdir -p "$out"
[[ -x $build/make_reference ]] || { echo "no $build/make_reference"; exit 1; }
[[ -x $osm ]] || { echo "no $osm"; exit 1; }
sum=$out/summary.txt

# --- make_reference, one thread ---------------------------------------------
"$build/make_reference" "$kin" sweep "$out/ours.bin" --n "$n" --dt "$dt" --T-min "$tmin" \
  --T-max "$tmax" --phi "$phi" --fuel "$fuel" --P 101325 --rtol "$rtol" --atol-Y 1e-12 \
  --atol-T 1e-6 --unconstrained 1 --threads 1 > "$out/ours.log" 2>&1 || { echo "make_reference failed"; exit 1; }
t_ours=$(command grep -oE "integration [0-9.]+ s" "$out/ours.log" | command grep -oE "[0-9.]+")

# --- OpenSMOKE++ BatchReactor, the same sweep; and one point, for its start-up
osm_run() {  # osm_run <dir> <points>
  mkdir -p "$1"
  cat > "$1/input.dic" <<EOF
Dictionary BatchReactor
{
    @KineticsFolder      $kin;
    @Type                NonIsothermal-ConstantPressure;
    @InitialStatus       initial-mixture;
    @EndTime             $dt s;
    @OdeParameters       ode-parameters;
    @ParametricAnalysis  parametric-analysis;
    @Options             output-options;
}
Dictionary initial-mixture
{
    @Temperature       $tmin K;
    @Pressure          101325 Pa;
    @EquivalenceRatio  $phi;
    @FuelMoles         $fuel 1;
    @OxidizerMoles     O2 0.21 N2 0.79;
}
Dictionary ode-parameters
{
    @OdeSolver          $solver;
    @AbsoluteTolerance  1e-12;
    @RelativeTolerance  $rtol;
}
Dictionary parametric-analysis
{
    @Type             temperature;
    @NumberOfPoints   $2;
    @MinimumValue     $tmin K;
    @MaximumValue     $tmax K;
    @NumberOfThreads  1;
}
Dictionary output-options
{
    @StepsFile         1000000;
    @StepsVideo        1000000;
    @VerboseASCIIFile  false;
    @VerboseVideo      false;
}
EOF
  local t0 t1
  t0=$(date +%s.%N)
  (cd "$1" && "$osm" --input input.dic < /dev/null > run.log 2>&1)
  local rc=$?
  t1=$(date +%s.%N)
  if [[ $rc != 0 ]] || command grep -q "Fatal error" "$1/run.log"; then
    echo "OpenSMOKE++ failed in $1 (run.log)"; exit 1
  fi
  echo "$t1 - $t0" | bc -l
}
t_osm=$(osm_run "$out/opensmoke" "$n")
t_osm1=$(osm_run "$out/opensmoke1" 2)

# --- end temperatures --------------------------------------------------------
python3 - "$out/ours.bin" "$out/opensmoke/Output/ParametricAnalysis.out" "$t_ours" "$t_osm" \
  "$t_osm1" "$n" > "$sum" <<'EOF'
import sys
import numpy as np
ds, pa, t_ours, t_osm, t_osm1, n = sys.argv[1:7]
t_ours, t_osm, t_osm1, n = float(t_ours), float(t_osm), float(t_osm1), int(n)
head, ns, nn = {}, 0, 0
with open(ds, "rb") as f:
    for line in iter(f.readline, b""):
        line = line.decode().rstrip("\n")
        if line == "data":
            break
        k, _, v = line.partition(" ")
        head[k] = v
    ns, nn = int(head["ns"]), int(head["n"])
    f.read(4 * nn + 8 * nn + 3 * 8 * nn)            # kind, steps, P, rho, cp
    y0 = np.frombuffer(f.read(8 * nn * (ns + 1)), dtype=np.float64).reshape(nn, ns + 1)
    y1 = np.frombuffer(f.read(8 * nn * (ns + 1)), dtype=np.float64).reshape(nn, ns + 1)
f.close()
o = np.loadtxt(pa, skiprows=1)
T0o, To = o[:, 1], o[:, 4]
T0c, Tc = y0[:, ns], y1[:, ns]
if not np.allclose(T0o, T0c, rtol=0, atol=1e-6):
    print("WARNING: initial temperatures differ (max %.3g K)" % np.abs(T0o - T0c).max())
dT = Tc - To
ign_c, ign_o = (Tc - T0c > 400).sum(), (To - T0o > 400).sum()
loop = t_osm - t_osm1 * 1.0   # the 2-point run is start-up plus 2 states
print(f"states {n}, T0 {T0c.min():.0f}-{T0c.max():.0f} K, dt {head['dt']} s, mechanism {head['mechanism']}")
print(f"make_reference (CVODE BDF, dense DQ J, frozen rho cp), 1 thread: {t_ours:.3f} s integration loop")
print(f"OpenSMOKE++ BatchReactor, 1 thread: {t_osm:.3f} s process, {t_osm1:.3f} s for 2 points "
      f"(start-up), so about {loop:.3f} s for {n - 2} states")
print(f"cost per state: make_reference {1e3 * t_ours / n:.3f} ms, OpenSMOKE++ {1e3 * loop / (n - 2):.3f} ms, "
      f"ratio OpenSMOKE++ / make_reference {loop / (n - 2) / (t_ours / n):.2f}")
print(f"states that ignite (T rises over 400 K): make_reference {ign_c}, OpenSMOKE++ {ign_o}")
print(f"end T, make_reference - OpenSMOKE++: median {np.median(np.abs(dT)):.3g} K, "
      f"largest {np.abs(dT).max():.3g} K (at T0 {T0c[np.argmax(np.abs(dT))]:.1f} K)")
EOF
cat "$sum"
