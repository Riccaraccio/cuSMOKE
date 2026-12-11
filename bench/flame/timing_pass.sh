#!/usr/bin/env bash
# One timing pass of the Phase 2 flames: for each mechanism, the hooked flame in
# each configuration of RUNS, one run at a time (no other load: the timings are
# wall clock).
#
#   [RUNS="cpu gpu-warp ..."] bench/flame/timing_pass.sh <flame-exe> <results-dir> [mechanism ...]
#
# Configurations (default RUNS="cpu gpu-warp gpu-thread"):
#   cpu            CPU kinetics, plain finite-difference Jacobians (OpenSMOKE++ as is)
#   gpu-warp       residual rates on the GPU, warp per point
#   gpu-thread     residual rates on the GPU, thread per point
#   split-cpu      split Jacobians (M2.4), chemistry blocks on the CPU, CPU residual
#   split-gpu      split Jacobians, blocks and residual rates on the GPU (warp)
#   split-gpujac   split Jacobians, blocks on the GPU (warp), residual rates on the CPU
#   split-cpu-tp, split-gpu-tp   as split-cpu, split-gpu, with the transport of the
#                  points a finite-difference group leaves unchanged reused
#                  (@SplitJacobianTransport points)
#   split-cpu-tt, split-gpu-tt   also the T-only species properties reused at the
#                  Y columns (@SplitJacobianTransport temperature)
#   split-gpu-gt   as split-gpu, with the transport on the GPU too
#                  (@cuSMOKETransport: a batch per residual call, a table per Jacobian)
#   split-gpu-gtc  as split-gpu-gt, the GPU transport and rates checked against
#                  the CPU every 50 calls (@cuSMOKECheck 50)
# Default mechanisms: hydrogen gri30 creck2003_c1c3_ht_114. Serial CPU
# (OMP_NUM_THREADS=MKL_NUM_THREADS=1), as OpenSMOKE++'s flame is serial.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exe=$1; results=$2; shift 2
mechs=("$@")
[[ ${#mechs[@]} -gt 0 ]] || mechs=(hydrogen gri30 creck2003_c1c3_ht_114)
runs=(${RUNS:-cpu gpu-warp gpu-thread})

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for m in "${mechs[@]}"; do
  for r in "${runs[@]}"; do
    case $r in
      cpu)          extra=() ;;
      gpu-warp)     extra=("@cuSMOKE true;") ;;
      gpu-thread)   extra=("@cuSMOKE true;" "@cuSMOKEKernel thread;") ;;
      split-cpu)    extra=("@SplitJacobian true;") ;;
      split-gpu)    extra=("@SplitJacobian true;" "@cuSMOKE true;") ;;
      split-gpujac) extra=("@SplitJacobian true;" "@cuSMOKE true;" "@cuSMOKEResidual false;") ;;
      split-cpu-tp) extra=("@SplitJacobian true;" "@SplitJacobianTransport points;") ;;
      split-cpu-tt) extra=("@SplitJacobian true;" "@SplitJacobianTransport temperature;") ;;
      split-gpu-tp) extra=("@SplitJacobian true;" "@cuSMOKE true;" "@SplitJacobianTransport points;") ;;
      split-gpu-tt) extra=("@SplitJacobian true;" "@cuSMOKE true;" "@SplitJacobianTransport temperature;") ;;
      split-gpu-gt) extra=("@SplitJacobian true;" "@cuSMOKE true;" "@cuSMOKETransport true;") ;;
      split-gpu-gtc) extra=("@SplitJacobian true;" "@cuSMOKE true;" "@cuSMOKETransport true;" "@cuSMOKECheck 50;") ;;
      *) echo "unknown configuration $r" >&2; exit 2 ;;
    esac
    "$here/run_flame.sh" "$exe" "$here/$m" "$results" "$r" ${extra[@]+"${extra[@]}"}
  done
done
