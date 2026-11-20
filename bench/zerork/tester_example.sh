#!/bin/bash
# Zero-RK's cfd_plugin_tester on cuSMOKE's own CHEMKIN files: hydrogen and
# GRI 3.0, constant pressure and constant volume, dense direct and sparse
# (SPGMR + preconditioner). 64 reactors, phi 1 fuel/air, T0 1000-1600 K,
# 1 atm, 10 calls of 0.1 ms; rtol 1e-8, atol 1e-18. A smoke test of the
# install and of the mechanism files, not a benchmark (BUILD.md).
#
#   bench/zerork/tester_example.sh <zerork-prefix> <out-dir>
#
# Writes <out-dir>/<mech>_cv<0|1>_<dense|sparse>.{stdout,log} and the
# per-reactor histories <tag>_NNN.hist; prints one summary line per run.
set -uo pipefail
zrk=${1:?usage: $0 <zerork-prefix> <out-dir>}
out=${2:?usage: $0 <zerork-prefix> <out-dir>}
root=$(cd "$(dirname "$0")/../.." && pwd)
kin=$root/tests/kinetics
exe=$zrk/bin/zerork_cfd_plugin_tester.x
[[ -x $exe ]] || { echo "no $exe"; exit 1; }
export LD_LIBRARY_PATH=$zrk/lib:$zrk/lib64:${LD_LIBRARY_PATH:-}
mkdir -p "$out"

run() {  # run <mech> <fuel> <constant_volume> <dense|sparse>
  local mech=$1 fuel=$2 cv=$3 mode=$4 tag=$1_cv$3_$4 d a i pt=3.2e-5
  [[ $mech == gri30 ]] && pt=6.4e-5   # the example's values for H2 and DME (39 species)
  if [[ $mode == dense ]]; then d=1 a=0 i=0; else d=0 a=1 i=1; fi
  # preconditioner_threshold is required: without it the plugin ignores the
  # whole file ("Failed to parse options file") and runs its defaults.
  cat > "$out/${tag}_zrk.yml" <<EOF
mechanism_parsing_log: $out/${mech}.cklog
reactor_timing_log: $out/${tag}.log
preconditioner_threshold: $pt
relative_tolerance: 1.0e-08
absolute_tolerance: 1.0e-18
dense: $d
analytic: $a
iterative: $i
gpu: 0
integrator: 0
max_steps: 100000
n_reactors_max: 2048
sort_reactors: 0
EOF
  cat > "$out/${tag}_in.yml" <<EOF
mechanism_file: $kin/$mech/kinetics.CKI
thermo_file: $kin/$mech/thermo.TMD
zerork_cfd_plugin_input: $out/${tag}_zrk.yml
n_reactors: 64
n_print_reactors: 64
fuel_composition: { $fuel: 1.0 }
oxidizer_composition: { O2: 0.21, N2: 0.79 }
solution_time: 1.0e-3
print_dt: 1.0e-4
n_steps: 10
delta_temperature_ignition: 400.0
constant_volume: $cv
temperature_min: 1000.0
temperature_max: 1600.0
pressure_min: 101325.0
pressure_max: 101325.0
phi_min: 1.0
phi_max: 1.0
egr_min: 0.0
egr_max: 0.0
reactor_history_file_prefix: $out/${tag}
EOF
  "$exe" "$out/${tag}_in.yml" > "$out/${tag}.stdout" 2>&1
  local rc=$?
  if grep -q -i "failed to parse" "$out/${tag}.stdout"; then echo "$tag: options file not parsed"; return 1; fi
  # solve time: avg_time_total summed over the calls (the timing log)
  python3 -I - "$out" "$tag" "$rc" <<'EOF'
import sys, glob
out, tag, rc = sys.argv[1:]
log = [l for l in open(f"{out}/{tag}.log")]
hdr = log[0].lstrip('#').split()
rows = [l.split() for l in log[1:] if l.strip()]
t = sum(float(r[hdr.index('avg_time_total')]) for r in rows)
steps = sum(float(r[hdr.index('n_steps_avg')]) for r in rows)
Tend = []
for f in sorted(glob.glob(f"{out}/{tag}_[0-9]*.hist")):
    last = [l for l in open(f) if l.strip() and not l.startswith('#')][-1]
    Tend.append(float(last.split()[2]))
print(f"{tag:22s} exit {rc}  reactors {len(Tend)}  T_end {min(Tend):7.1f}..{max(Tend):7.1f} K"
      f"  solve {t:.3f} s  steps (sum of per-call means) {steps:.0f}")
EOF
}

for cv in 0 1; do
  for mode in dense sparse; do
    run hydrogen H2 $cv $mode
    run gri30 CH4 $cv $mode
  done
done
