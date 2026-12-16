#!/bin/bash
# Builds Zero-RK with its GPU path (ENABLE_GPU, MAGMA), for pair 3 of README.md.
# BUILD.md, "GPU".
#
#   bash build_zerork_gpu.sh <src> <build> <prefix> <arch> [jobs]
#
#   laptop:  bash bench/zerork/build_zerork_gpu.sh ~/src/zero-rk ~/src/zero-rk-build-gpu \
#              ~/opt/zerork-gpu 75 2
#   cluster: ZERORK_CLUSTER=1 bash build_zerork_gpu.sh $R/src $R/build-gpu $R/gpu 80 4
#            (R=/global-scratch/flash_pool/rcaraccio/zerork; sources cluster_env.sh)
#
# Zero-RK's configure downloads and builds MAGMA 2.10 and SUNDIALS 5.8 (with
# CUDA and MAGMA dense) as external projects, at configure time. Neither gets
# CMAKE_CUDA_COMPILER, so CUDA 12.6 goes first on PATH and in CUDACXX /
# CUDAToolkit_ROOT: otherwise they find another nvcc (the laptop also has
# Ubuntu's CUDA 12.0 in /usr/bin). The source must be at the commit of the CPU
# builds (672186f).
set -euo pipefail
src=${1:?usage: $0 <src> <build> <prefix> <arch> [jobs]}
build=${2:?}
prefix=${3:?}
arch=${4:?}
jobs=${5:-2}
here=$(cd "$(dirname "$0")" && pwd)

if [[ -n ${ZERORK_CLUSTER:-} ]]; then
  source "$here/cluster_env.sh"
  CUDA=${CUDA:-/software/chimica2/tools/cuda/cuda-12.6}
  OMPI_BIN=$OMPI/bin
  unset NVCC_PREPEND_FLAGS ONEAPI_ROOT
else
  CUDA=${CUDA:-/usr/local/cuda-12.6}
  CMAKE=cmake
  OMPI_BIN=/usr/bin   # Open MPI (MPICH is installed too: name the wrappers)
fi
export PATH=$CUDA/bin:$PATH
export CUDACXX=$CUDA/bin/nvcc CUDAToolkit_ROOT=$CUDA CUDA_PATH=$CUDA
export LD_LIBRARY_PATH=$CUDA/lib64:${LD_LIBRARY_PATH:-}
export CMAKE_BUILD_PARALLEL_LEVEL=$jobs   # the external projects, built at configure time

echo "Zero-RK source: $(cat "$src/.git/HEAD" 2>/dev/null) $(git -C "$src" rev-parse HEAD 2>/dev/null || true)"
echo "nvcc: $("$CUDACXX" --version | tail -1); c++: $(${CXX:-c++} --version | head -1); arch $arch; jobs $jobs"
mkdir -p "$build"
t0=$(date +%s)
$CMAKE -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DENABLE_MPI=ON -DMPI_C_COMPILER=$OMPI_BIN/mpicc -DMPI_CXX_COMPILER=$OMPI_BIN/mpicxx \
  -DENABLE_GPU=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_COMPILER="$CUDACXX" \
  -DCCCL_DIR="$CUDA/lib64/cmake/cccl" \
  > "$build.configure.log" 2>&1 \
  || { echo "configure failed: $build.configure.log"; tail -40 "$build.configure.log"; exit 1; }
echo "configure (MAGMA, SUNDIALS 5 included): $(( $(date +%s) - t0 )) s"
grep -E "^(ZERORK_HAVE_MAGMA|ZERORK_HAVE_MKL|ZERORK_EXP_LIBC|ENABLE_GPU|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER):" \
  "$build/CMakeCache.txt" || true
make -C "$build" -j "$jobs" > "$build.build.log" 2>&1 \
  || { echo "build failed: $build.build.log"; tail -40 "$build.build.log"; exit 1; }
make -C "$build" install > "$build.install.log" 2>&1
echo "build + install: $(( $(date +%s) - t0 )) s"
# Zero-RK's own tests (CPU and GPU ones); one at a time on the laptop's GPU.
"${CMAKE%cmake}ctest" --test-dir "$build" -j 1 > "$build.ctest.log" 2>&1 || true
tail -4 "$build.ctest.log"
echo BUILD_ZERORK_GPU_DONE
