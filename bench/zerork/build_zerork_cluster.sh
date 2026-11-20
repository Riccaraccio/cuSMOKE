#!/bin/bash
# Builds Zero-RK's CPU libraries on the bovisa cluster's login node, outside the
# home directory (its 10 GB quota is nearly full). BUILD.md, "Cluster".
#
#   bash build_zerork_cluster.sh [root]     (default /global-scratch/flash_pool/rcaraccio/zerork)
#
# <root>/src (git clone at the commit the laptop uses), <root>/build-cpu,
# <root>/cpu (install). gcc 13.2 (as cuSMOKE's build), Open MPI 4.1.8 with its
# wrappers pointed at gcc 13.2, cmake 3.31 (CMake 4 refuses the bundled
# googletest), MKL 2025.3: Zero-RK then links MKL statically and sequentially
# for BLAS/LAPACK and uses MKL's vector exp. Compiled without -march, so the
# login node's binaries run on the compute nodes (AMD EPYC on the A30 node).
set -euo pipefail
root=${1:-/global-scratch/flash_pool/rcaraccio/zerork}
commit=672186f548886f4a364cbab414bf65608ae454ec
jobs=4

GCC=/software/chimica2/tools/gcc/gcc-13.2.0
OMPI=/software/chimica2/libraries/openmpi/openmpi-4.1.8-gcc-12.5.0
CMAKE=/software/chimica2/tools/cmake/cmake-3.31.0-gcc-14.2.0/bin/cmake
export PATH=$GCC/bin:/software/chimica2/tools/binutils/binutils-2.40-gcc-9.2.0/bin:$OMPI/bin:$PATH
# gcc 14's libstdc++ first: cmake 3.31 is built with gcc 14 (CXXABI_1.3.15), and the
# Makefiles call cmake throughout; it is backward compatible with gcc 13's code, so
# run Zero-RK's programs with this LD_LIBRARY_PATH too.
GCC14=/software/chimica2/tools/gcc/gcc-14.2.0
export LD_LIBRARY_PATH=$GCC14/lib64:$GCC/lib:$GCC/lib64:/software/chimica2/tools/binutils/binutils-2.40-gcc-9.2.0/lib:/software/chimica2/libraries/mpfr/mpfr-4.2.1-gcc-12.2.0/lib/:/software/chimica2/libraries/isl/isl-0.24/lib/:$OMPI/lib:${LD_LIBRARY_PATH:-}
export OMPI_CC=$GCC/bin/gcc OMPI_CXX=$GCC/bin/g++ OMPI_FC=$GCC/bin/gfortran
export MKLROOT=/software/chimica2/libraries/intel/oneapi/mkl/2025.3
export CC=$GCC/bin/gcc CXX=$GCC/bin/g++ FC=$GCC/bin/gfortran
export CMAKE_BUILD_PARALLEL_LEVEL=$jobs
unset ONEAPI_ROOT

mkdir -p "$root"
if [[ ! -d $root/src/.git ]]; then
  git clone https://github.com/LLNL/zero-rk.git "$root/src"
fi
git -C "$root/src" fetch --quiet origin
git -C "$root/src" checkout --quiet "$commit"
echo "Zero-RK at $(git -C "$root/src" rev-parse HEAD)"
echo "gcc: $($CC --version | head -1); mpicxx -> $(mpicxx --version | head -1); cmake: $($CMAKE --version | head -1)"

$CMAKE -S "$root/src" -B "$root/build-cpu" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$root/cpu" -DENABLE_MPI=ON \
  -DMPI_C_COMPILER=$OMPI/bin/mpicc -DMPI_CXX_COMPILER=$OMPI/bin/mpicxx \
  -DMPI_Fortran_COMPILER=$OMPI/bin/mpifort > "$root/build-cpu.configure.log" 2>&1 \
  || { echo "configure failed: $root/build-cpu.configure.log"; tail -30 "$root/build-cpu.configure.log"; exit 1; }
grep -E "ZERORK_HAVE_MKL|ZERORK_MKLROOT|ZERORK_EXP_LIBC" "$root/build-cpu/CMakeCache.txt" || true
make -C "$root/build-cpu" -j $jobs > "$root/build-cpu.build.log" 2>&1 \
  || { echo "build failed: $root/build-cpu.build.log"; tail -30 "$root/build-cpu.build.log"; exit 1; }
make -C "$root/build-cpu" install > "$root/build-cpu.install.log" 2>&1
"${CMAKE%cmake}ctest" --test-dir "$root/build-cpu" -j $jobs 2>&1 | tail -3 || true
echo BUILD_ZERORK_CLUSTER_DONE
