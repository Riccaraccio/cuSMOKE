#!/bin/bash
# Pair 1 of bench/zerork/README.md: OpenSMOKE++'s BatchReactor against Zero-RK's
# CPU plugin, constant volume (OpenSMOKE++ has an analytic Jacobian only for
# NonIsothermal-ConstantVolume), on the same states, one core each.
#
# States: make_reference's sweep (fresh fuel/air at --phi, T0 evenly spaced
# over [T-min, T-max], 1 atm); OpenSMOKE++ builds the same sweep from the same
# definition (T0 checked). Runs, at every --rtols value and at --tight:
#   zrk_sparse   Zero-RK, CVODE + SPGMR, analytic preconditioner (its default)
#   zrk_dense    Zero-RK, CVODE, dense direct, finite-difference J
#   osm_analytic OpenSMOKE++, its BDF, @AnalyticalJacobian true
#   osm_fd       OpenSMOKE++, its BDF, finite-difference J
#   osm_sparselu OpenSMOKE++, analytic J, @SparseSolver EigenSparseLU
#   osm_bicgstab OpenSMOKE++, analytic J, EigenBiCGSTAB + ILUT preconditioner
#   osm_pardiso  OpenSMOKE++, analytic J, @SparseSolver Pardiso (MKL builds)
# (--osm-setups chooses among them, default "analytic fd"; analytic is the
# OpenSMOKE++ reference, so it always runs.)
# Both codes take one atol for every variable (--atol, tight: --tight-atol).
#
# Time per state: zerork_batch times the solve alone (fastest of --repeat);
# OpenSMOKE++ is timed as a process, minus a 2-point run of the same setup
# (start-up and kinetics read), over n - 2 states, as opensmoke_calibration.sh.
#
# Accuracy: the tight runs of the two codes against each other (parity), and
# every run against the tight run of its own code and of the other code, in
# tolerance units of the run: max_k |y_k - ref_k| / (rtol |ref_k| + atol) over
# the species mass fractions and T.
#
#   bench/zerork/opensmoke_vs_zerork.sh <cusmoke-build> <zerork_batch> [options]
#
# Options (defaults): --mech gri30, --n 200, --dt 1e-3, --T-min 1000,
# --T-max 1600, --phi 1, --fuel CH4, --rtols "1e-6 1e-8 1e-10", --atol 1e-12,
# --tight 1e-12, --tight-atol 1e-14, --threshold 6.4e-5 (Zero-RK's
# preconditioner_threshold), --repeat 3 (Zero-RK solves) and --osm-repeat 3
# (OpenSMOKE++ processes, the fastest kept, start-up run too), --zrk-mech F
# (the CHEMKIN file Zero-RK reads, default the mechanism's kinetics.CKI; use
# match_opensmoke_calorie.py's output for OpenSMOKE++'s activation energies), --opensmoke <OpenSMOKEpp_BatchReactor.sh>
# (default ~/OpenSMOKEppSolvers/build/OpenSMOKEpp_BatchReactor.sh),
# --out DIR (default bench/results/osm_vs_zrk_<mech>_<host>_<date>).
# Writes <out>/results.csv and <out>/summary.txt.
set -uo pipefail

build=${1:?usage: $0 <cusmoke-build> <zerork_batch> [options]}
zrk=${2:?usage: $0 <cusmoke-build> <zerork_batch> [options]}
shift 2
mech=gri30 n=200 dt=1e-3 tmin=1000 tmax=1600 phi=1 fuel=CH4
rtols="1e-6 1e-8 1e-10" atol=1e-12 tight=1e-12 tight_atol=1e-14 thr=6.4e-5 repeat=3
osm_repeat=3 zmech="" osm_setups="analytic fd"
osm=$HOME/OpenSMOKEppSolvers/build/OpenSMOKEpp_BatchReactor.sh
out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mech) mech="$2" ;; --n) n="$2" ;; --dt) dt="$2" ;; --T-min) tmin="$2" ;;
    --T-max) tmax="$2" ;; --phi) phi="$2" ;; --fuel) fuel="$2" ;; --rtols) rtols="$2" ;;
    --atol) atol="$2" ;; --tight) tight="$2" ;; --tight-atol) tight_atol="$2" ;;
    --threshold) thr="$2" ;; --repeat) repeat="$2" ;; --osm-repeat) osm_repeat="$2" ;;
    --zrk-mech) zmech="$2" ;; --osm-setups) osm_setups="$2" ;; --opensmoke) osm="$2" ;; --out) out="$2" ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift 2
done
root=$(cd "$(dirname "$0")/../.." && pwd)
kdir=$root/tests/kinetics/$mech
kin=$kdir/kinetics-compiled
[[ -z "$zmech" ]] && zmech=$kdir/kinetics.CKI
[[ -z "$out" ]] && out=$root/bench/results/osm_vs_zrk_${mech}_$(hostname -s)_$(date +%Y%m%d-%H%M)
mkdir -p "$out"
[[ -x $build/make_reference ]] || { echo "no $build/make_reference"; exit 1; }
[[ -x $zrk ]] || { echo "no $zrk"; exit 1; }
[[ -x $osm ]] || { echo "no $osm"; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # serial, both codes
csv=$out/results.csv
echo "code,setup,rtol,atol,n,time_s,ms_per_state" > "$csv"

# --- states --------------------------------------------------------------------
"$build/make_reference" "$kin" sweep "$out/states.bin" --n "$n" --dt "$dt" --T-min "$tmin" \
  --T-max "$tmax" --phi "$phi" --fuel "$fuel" --P 101325 --rtol 1e-6 --atol-Y 1e-12 \
  --atol-T 1e-6 --unconstrained 1 --threads 4 > "$out/states.log" 2>&1 \
  || { echo "make_reference failed ($out/states.log)"; exit 1; }

# --- Zero-RK -------------------------------------------------------------------
zrk_run() {  # zrk_run <sparse|dense> <rtol> <atol>
  local d=$out/zrk_$1_$2
  mkdir -p "$d"
  "$zrk" "$out/states.bin" "$zmech" "$kdir/thermo.TMD" "$d/out.bin" --cv 1 \
    --solver "$1" --rtol "$2" --atol "$3" --threshold "$thr" --repeat "$repeat" --log-dir "$d" \
    > "$d/run.log" 2>&1 || { echo "zerork_batch failed ($d/run.log)"; exit 1; }
  local t
  t=$(command grep -oE "^solve [0-9.]+ s" "$d/run.log" | command grep -oE "[0-9.]+")
  echo "zerork,$1,$2,$3,$n,$t,$(echo "1000*$t/$n" | bc -l)" >> "$csv"
}

# --- OpenSMOKE++ ---------------------------------------------------------------
osm_dict() {  # osm_dict <dir> <points> <analytic true|false> <rtol> <atol> [sparse lines]
  mkdir -p "$1"
  cat > "$1/input.dic" <<EOF
Dictionary BatchReactor
{
    @KineticsFolder      $kin;
    @Type                NonIsothermal-ConstantVolume;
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
    @OdeSolver          OpenSMOKE;
    @AnalyticalJacobian $3;
${6:-}    @AbsoluteTolerance  $5;
    @RelativeTolerance  $4;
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
}
osm_time() {  # osm_time <dir>: wall seconds of a run, the fastest of --osm-repeat
  local t0 t1 t best=""
  for ((k = 0; k < osm_repeat; ++k)); do
    t0=$(date +%s.%N)
    (cd "$1" && "$osm" --input input.dic < /dev/null > run.log 2>&1)
    local rc=$?
    t1=$(date +%s.%N)
    if [[ $rc != 0 ]] || command grep -q "Fatal error" "$1/run.log"; then
      echo "OpenSMOKE++ failed in $1 (run.log)" >&2; exit 1
    fi
    t=$(echo "$t1 - $t0" | bc -l)
    if [[ -z $best ]] || (( $(echo "$t < $best" | bc -l) )); then best=$t; fi
  done
  echo "$best"
}
osm_run() {  # osm_run <analytic|fd|sparselu|bicgstab|pardiso> <rtol> <atol>
  local aj=true sp=""
  case $1 in
    analytic) ;;
    fd) aj=false ;;
    sparselu) sp="    @SparseSolver       EigenSparseLU;"$'\n' ;;
    pardiso) sp="    @SparseSolver       Pardiso;"$'\n' ;;
    bicgstab) sp="    @SparseSolver       EigenBiCGSTAB;"$'\n'"    @SparsePreconditioner ILUT;"$'\n' ;;
    *) echo "unknown OpenSMOKE++ setup $1" >&2; exit 2 ;;
  esac
  local d=$out/osm_$1_$2
  osm_dict "$d" "$n" "$aj" "$2" "$3" "$sp"
  osm_dict "$d/startup" 2 "$aj" "$2" "$3" "$sp"
  local tn t2
  tn=$(osm_time "$d") || exit 1
  t2=$(osm_time "$d/startup") || exit 1
  local t
  t=$(echo "($tn - $t2) * $n / ($n - 2)" | bc -l)
  if (( $(echo "$t <= 0" | bc -l) )); then
    echo "WARNING: OpenSMOKE++ $1 at rtol $2: start-up run as slow as the full one; use a larger --n" >&2
  fi
  echo "opensmoke,$1,$2,$3,$n,$t,$(echo "1000*$t/$n" | bc -l)" >> "$csv"
}

for r in $tight $rtols; do
  a=$atol
  [[ $r == "$tight" ]] && a=$tight_atol
  echo "rtol $r atol $a: Zero-RK sparse, dense; OpenSMOKE++ analytic $osm_setups"
  zrk_run sparse "$r" "$a"
  zrk_run dense "$r" "$a"
  osm_run analytic "$r" "$a"
  for su in $osm_setups; do
    [[ $su == analytic ]] || osm_run "$su" "$r" "$a"
  done
done

# --- accuracy and summary ------------------------------------------------------
python3 -I - "$out" "$tight" "$tmin" "$tmax" > "$out/summary.txt" <<'EOF'
import sys, csv
import numpy as np
out, tight, tmin, tmax = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])

def read_dataset(path):
    head = {}
    with open(path, "rb") as f:
        for line in iter(f.readline, b""):
            line = line.decode().rstrip("\n")
            if line == "data":
                break
            k, _, v = line.partition(" ")
            head[k] = v
        ns, n = int(head["ns"]), int(head["n"])
        f.read(4 * n + 8 * n + 3 * 8 * n)
        y0 = np.frombuffer(f.read(8 * n * (ns + 1)), dtype=np.float64).reshape(n, ns + 1)
        y1 = np.frombuffer(f.read(8 * n * (ns + 1)), dtype=np.float64).reshape(n, ns + 1)
    return head, y0, y1

head, y0, _ = read_dataset(f"{out}/states.bin")
species = head["species"].split()
ns = len(species)

def osm_end(path):
    with open(path) as f:
        cols = f.readline().split()
    o = np.loadtxt(path, skiprows=1, ndmin=2)
    name = [c.rsplit("(", 1)[0] for c in cols]
    idx = {c: i for i, c in enumerate(name)}
    y = np.empty((o.shape[0], ns + 1))
    for k, s in enumerate(species):
        y[:, k] = o[:, idx[s + "_w"]]
    y[:, ns] = o[:, idx["T[K]"]]
    return o[:, idx["T0[K]"]], y

rows = list(csv.DictReader(open(f"{out}/results.csv")))
runs = {}
for r in rows:
    key = (r["code"], r["setup"], r["rtol"])
    if r["code"] == "zerork":
        runs[key] = read_dataset(f"{out}/zrk_{r['setup']}_{r['rtol']}/out.bin")[2]
    else:
        T0o, y = osm_end(f"{out}/osm_{r['setup']}_{r['rtol']}/Output/ParametricAnalysis.out")
        if not np.allclose(T0o, y0[:, ns], rtol=0, atol=1e-6):
            print(f"WARNING: OpenSMOKE++ T0 differ from the states (max {np.abs(T0o - y0[:, ns]).max():.3g} K)")
        runs[key] = y

def tol_units(y, ref, rtol, atol):
    return (np.abs(y - ref) / (rtol * np.abs(ref) + atol)).max(axis=1)

ref_z = runs[("zerork", "sparse", tight)]
ref_o = runs[("opensmoke", "analytic", tight)]
T0 = y0[:, ns]
ign = (ref_o[:, ns] - T0) > 400
print(f"mechanism {head['mechanism']}, {len(T0)} states, T0 {tmin:g}-{tmax:g} K, dt {head['dt']} s, "
      f"constant volume; {ign.sum()} ignite (T rises over 400 K, OpenSMOKE++ tight)")
d = np.abs(ref_z - ref_o)
dT = d[:, ns]
print(f"\nParity, Zero-RK sparse vs OpenSMOKE++ analytic, both at rtol {tight}:")
print(f"  end T: median {np.median(dT):.3g} K, largest {dT.max():.3g} K (at T0 {T0[np.argmax(dT)]:.1f} K)")
print(f"  mass fractions: largest |dY| {d[:, :ns].max():.3g} "
      f"({species[int(np.argmax(d[:, :ns].max(axis=0)))]}), median over states of the largest "
      f"{np.median(d[:, :ns].max(axis=1)):.3g}")
for lab, m in (("non-igniting", ~ign), ("igniting", ign)):
    if m.any():
        print(f"  {lab:12s} states: largest |dT| {dT[m].max():.3g} K, largest |dY| {d[m, :ns].max():.3g}")

print("\nEvery run, error in its own tolerance units (max over T and Y_k; median and max over states)")
print(f"{'code':10s} {'setup':9s} {'rtol':>7s} {'ms/state':>9s}  {'vs own tight':>21s}  {'vs other tight':>21s}")
for r in rows:
    key = (r["code"], r["setup"], r["rtol"])
    y = runs[key]
    rt, at = float(r["rtol"]), float(r["atol"])
    own, other = (ref_z, ref_o) if r["code"] == "zerork" else (ref_o, ref_z)
    e1 = tol_units(y, own, rt, at)
    e2 = tol_units(y, other, rt, at)
    tag = "(ref)" if r["rtol"] == tight and r["setup"] in ("sparse", "analytic") else ""
    print(f"{r['code']:10s} {r['setup']:9s} {r['rtol']:>7s} {float(r['ms_per_state']):9.3f}  "
          f"{np.median(e1):9.3g} {e1.max():9.3g} {tag:5s}  {np.median(e2):9.3g} {e2.max():9.3g}")
EOF
cat "$out/summary.txt"
