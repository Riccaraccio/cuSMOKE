#!/bin/bash
# SGE job: pair 1 of bench/zerork/README.md on the cluster. OpenSMOKE++'s
# BatchReactor against Zero-RK's CPU plugin, constant volume, on the A30 node's
# CPU (the CPU of the cuSMOKE speedup curve), for several mechanisms, batch
# sizes N and core counts P. Timings only; the accuracy comes from the tight
# runs at N = 160 (analyze_cluster.py, on the laptop).
#
#   qsub bench/zerork/sge_osm_vs_zrk.sh            (from <root>, see below)
#   qsub -v MECHS="gri30",NS="160 1600" bench/zerork/sge_osm_vs_zrk.sh
#
# Expects (BUILD.md, "Cluster"), with root=/global-scratch/flash_pool/rcaraccio:
#   $root/zerork/cpu                          Zero-RK (build_zerork_cluster.sh)
#   $root/zerork/tools/build/zerork_batch     the driver, built against it
#   $root/opensmoke/build/OpenSMOKEpp_BatchReactor.sh  (build_opensmoke_cluster.sh)
#   $root/zerork/states/<mech>_n<N>.bin       make_reference sweep states (dt tiny)
#   $KIN/<mech>/{kinetics.CKI,thermo.TMD,kinetics-compiled}
#
# Parallel runs (P = 16): Zero-RK is one mpirun -np 16 (rank r takes states r,
# r+16, ...; the plugin balances the load as in a CFD code); OpenSMOKE++ has no
# MPI mode and runs as 16 concurrent processes on the same interleaved states
# (process c: T0 = Tmin + (c + 16 i) dT, a linspace of N/16 points). Serial runs
# (P = 1) at N = 160. Time per run: Zero-RK's solve call (slowest rank);
# OpenSMOKE++'s wall time minus the wall time of the same processes on 2 points
# each (start-up and kinetics read). OpenSMOKE++ runs in the node's $TMPDIR
# (it writes a folder per state that cannot be switched off).
#$ -N osm_vs_zrk
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o /global-scratch/flash_pool/rcaraccio/zerork/results/sge_osm_vs_zrk_$JOB_ID.out
#$ -l h_rt=24:00:00
#$ -q acch2.q
#$ -l h=node-c-1|node-c-2
#$ -pe smp 16
#$ -binding linear:16
set -uo pipefail

root=/global-scratch/flash_pool/rcaraccio
ZRK=$root/zerork/cpu
ZB=$root/zerork/tools/build/zerork_batch
OSM=$root/opensmoke/build/OpenSMOKEpp_BatchReactor.sh
STATES=$root/zerork/states
KIN=${KIN:-/global-scratch/bulk_pool/rcaraccio/gpu/cuSMOKE/tests/kinetics}
MECHS=${MECHS:-"hydrogen gri30 creck2003_c1c3_ht_114 creck2003_tot_ht_368 creck2003_tot_ht_lt_soot_nox_621"}
NS=${NS:-"160 1600 16000"}
RTOLS=${RTOLS:-"1e-6 1e-8 1e-10"}
ATOL=1e-12 TIGHT=1e-12 TIGHT_ATOL=1e-14
DT=1e-3 TMIN=1000 TMAX=1600 PHI=1
PPAR=${PPAR:-16}
out=$root/zerork/results/osm_vs_zrk_${JOB_ID:-local}
mkdir -p "$out"
work=${TMPDIR:-$out/tmp}/osm
mkdir -p "$work"
csv=$out/timings.csv

# --- environment: build_zerork_cluster.sh ------------------------------------
GCC=/software/chimica2/tools/gcc/gcc-13.2.0
GCC14=/software/chimica2/tools/gcc/gcc-14.2.0
OMPI=/software/chimica2/libraries/openmpi/openmpi-4.1.8-gcc-12.5.0
export PATH=$OMPI/bin:$GCC/bin:$PATH
export LD_LIBRARY_PATH=$GCC14/lib64:$GCC/lib64:$OMPI/lib:$ZRK/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one core per process
for f in "$ZB" "$OSM"; do [[ -x $f ]] || { echo "missing $f"; exit 1; }; done
[[ -e $(dirname "$OSM")/license.dat ]] || { echo "no OpenSMOKE++ license.dat next to $OSM"; exit 1; }

echo "host $(hostname), job ${JOB_ID:-local}, $(date)"
command grep -m1 "model name" /proc/cpuinfo
echo "slots ${NSLOTS:-?}, cores bound $(OMP_NUM_THREADS= nproc) ($(command grep Cpus_allowed_list /proc/self/status | cut -f2)), TMPDIR ${TMPDIR:-unset}"
df -h "$work" | tail -1   # OpenSMOKE++'s per-state folders: should be node-local
echo "mechs: $MECHS; N: $NS; rtol: $RTOLS (+ tight $TIGHT at N = 160)"
[[ -f $csv ]] || echo "mech,ns,n,p,code,setup,rtol,atol,time_s,wall_s,startup_s,ms_per_state,states_per_s" > "$csv"

now() { date +%s.%N; }
fsub() { echo "$1 - $2" | bc -l; }

zrk_run() {  # zrk_run <mech> <ns> <N> <P> <sparse|dense> <rtol> <atol> <threshold>
  local m=$1 ns=$2 n=$3 p=$4 s=$5 r=$6 a=$7 thr=$8
  local d=$out/$m/n$n/p$p/zrk_${s}_$r
  mkdir -p "$d"
  local t0 t1
  t0=$(now)
  mpirun -np "$p" --bind-to none "$ZB" "$STATES/${m}_n$n.bin" "$KIN/$m/kinetics.CKI" "$KIN/$m/thermo.TMD" \
    "$d/out.bin" --cv 1 --solver "$s" --rtol "$r" --atol "$a" --threshold "$thr" --dt $DT \
    --log-dir "$d" > "$d/run.log" 2>&1
  local rc=$?
  t1=$(now)
  local t
  t=$(awk '/^solve [0-9]/ {print $2; exit}' "$d/run.log")
  if [[ $rc != 0 || -z $t ]]; then echo "  FAILED zerork $s $m N=$n P=$p rtol=$r ($d/run.log)"; return 1; fi
  printf "%s,%s,%s,%s,zerork,%s,%s,%s,%s,%s,,%s,%s\n" "$m" "$ns" "$n" "$p" "$s" "$r" "$a" "$t" \
    "$(fsub "$t1" "$t0")" "$(echo "1000*$t/$n" | bc -l)" "$(echo "$n/$t" | bc -l)" >> "$csv"
  echo "  zerork $s P=$p rtol=$r: solve $t s"
}

osm_dict() {  # osm_dict <dir> <kin> <points> <Tmin> <Tmax> <rtol> <atol>
  mkdir -p "$1"
  cat > "$1/input.dic" <<EOF
Dictionary BatchReactor
{
    @KineticsFolder      $2;
    @Type                NonIsothermal-ConstantVolume;
    @InitialStatus       initial-mixture;
    @EndTime             $DT s;
    @OdeParameters       ode-parameters;
    @ParametricAnalysis  parametric-analysis;
    @Options             output-options;
}
Dictionary initial-mixture
{
    @Temperature       $4 K;
    @Pressure          101325 Pa;
    @EquivalenceRatio  $PHI;
    @FuelMoles         $FUEL 1;
    @OxidizerMoles     O2 0.21 N2 0.79;
}
Dictionary ode-parameters
{
    @OdeSolver          OpenSMOKE;
    @AnalyticalJacobian true;
    @AbsoluteTolerance  $7;
    @RelativeTolerance  $6;
}
Dictionary parametric-analysis
{
    @Type             temperature;
    @NumberOfPoints   $3;
    @MinimumValue     $4 K;
    @MaximumValue     $5 K;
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

osm_batch() {  # osm_batch <tag> <mech> <N> <P> <rtol> <atol> <points per process or 2>: wall seconds
  local tag=$1 m=$2 n=$3 p=$4 r=$5 a=$6 pts=$7
  local dT c lo hi
  dT=$(echo "($TMAX - $TMIN) / ($n - 1)" | bc -l)
  for ((c = 0; c < p; ++c)); do
    lo=$(echo "$TMIN + $c * $dT" | bc -l)
    if [[ $pts == 2 ]]; then hi=$(echo "$lo + $p * $dT" | bc -l); else hi=$(echo "$TMIN + ($c + $p * ($pts - 1)) * $dT" | bc -l); fi
    osm_dict "$work/$tag/c$c" "$KIN/$m/kinetics-compiled" "$pts" "$lo" "$hi" "$r" "$a"
  done
  local t0 t1 bad=0
  t0=$(now)
  for ((c = 0; c < p; ++c)); do
    (cd "$work/$tag/c$c" && "$OSM" --input input.dic < /dev/null > run.log 2>&1) &
  done
  wait
  t1=$(now)
  for ((c = 0; c < p; ++c)); do
    if command grep -q "Fatal error" "$work/$tag/c$c/run.log" || [[ ! -s $work/$tag/c$c/Output/ParametricAnalysis.out ]]; then bad=1; fi
  done
  [[ $bad == 0 ]] || return 1
  fsub "$t1" "$t0"
}

osm_run() {  # osm_run <mech> <ns> <N> <P> <rtol> <atol>
  local m=$1 ns=$2 n=$3 p=$4 r=$5 a=$6
  local tag=$m/n$n/p$p/osm_analytic_$r
  local tw ts
  tw=$(osm_batch "$tag" "$m" "$n" "$p" "$r" "$a" $((n / p))) \
    || { echo "  FAILED opensmoke $m N=$n P=$p rtol=$r ($work/$tag)"; return 1; }
  ts=$(osm_batch "$tag/startup" "$m" "$n" "$p" "$r" "$a" 2) || ts=0
  local t
  t=$(fsub "$tw" "$ts")
  # keep the end states, drop the per-state folders
  for ((c = 0; c < p; ++c)); do
    mkdir -p "$out/$tag/c$c"
    cp "$work/$tag/c$c/Output/ParametricAnalysis.out" "$work/$tag/c$c/input.dic" "$out/$tag/c$c/"
  done
  rm -rf "${work:?}/$tag"
  printf "%s,%s,%s,%s,opensmoke,analytic,%s,%s,%s,%s,%s,%s,%s\n" "$m" "$ns" "$n" "$p" "$r" "$a" "$t" \
    "$tw" "$ts" "$(echo "1000*$t/$n" | bc -l)" "$(echo "$n/$t" | bc -l)" >> "$csv"
  echo "  opensmoke analytic P=$p rtol=$r: wall $tw s, start-up $ts s"
}

for m in $MECHS; do
  case $m in
    hydrogen) FUEL=H2 thr=3.2e-5 ;;
    gri30) FUEL=CH4 thr=6.4e-5 ;;
    *) FUEL=CH4 thr=1.28e-4 ;;
  esac
  ns=$(command grep -a -m1 "^ns " "$STATES/${m}_n160.bin" | awk '{print $2}')
  dense=1
  (( ns > 120 )) && dense=0     # Zero-RK dense (FD J): only up to CRECK 114
  for n in $NS; do
    [[ -f $STATES/${m}_n$n.bin ]] || { echo "skip $m N=$n: no states"; continue; }
    plist=$PPAR
    [[ $n == 160 ]] && plist="1 $PPAR"
    for p in $plist; do
      rl=$RTOLS
      [[ $n == 160 && $p == "$PPAR" ]] && rl="$TIGHT $RTOLS"
      for r in $rl; do
        a=$ATOL
        [[ $r == "$TIGHT" ]] && a=$TIGHT_ATOL
        echo "$m (ns $ns) N=$n P=$p rtol=$r  $(date +%T)"
        zrk_run "$m" "$ns" "$n" "$p" sparse "$r" "$a" "$thr"
        [[ $dense == 1 && $r != "$TIGHT" ]] && zrk_run "$m" "$ns" "$n" "$p" dense "$r" "$a" "$thr"
        osm_run "$m" "$ns" "$n" "$p" "$r" "$a"
      done
    done
  done
done
echo "done $(date)"
