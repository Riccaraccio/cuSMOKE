#!/bin/bash
# Builds OpenSMOKE++'s BatchReactor on the bovisa cluster's login node, from
# copies of the laptop's OpenSMOKEpp and OpenSMOKEppSolvers sources (the
# cluster's ~/OpenSMOKEppSolvers is an older tree without a CMake build), so
# both machines run the same code. BUILD.md, "Cluster".
#
#   rsync -a -C ~/OpenSMOKEpp/ bovisa3:<root>/OpenSMOKEpp/
#   rsync -a -C --exclude 'build*' --exclude projects ~/OpenSMOKEppSolvers/ bovisa3:<root>/OpenSMOKEppSolvers/
#   bash build_opensmoke_cluster.sh [root]   (default /global-scratch/flash_pool/rcaraccio/opensmoke)
#
# Release (-O3), MKL 2025.3 static (OPENSMOKE_USE_MKL, as the laptop build),
# gcc 13.2 and the environment of build_zerork_cluster.sh. Builds only
# OpenSMOKEpp_BatchReactor.sh, into <root>/build.
set -euo pipefail
root=${1:-/global-scratch/flash_pool/rcaraccio/opensmoke}
jobs=4

GCC=/software/chimica2/tools/gcc/gcc-13.2.0
GCC14=/software/chimica2/tools/gcc/gcc-14.2.0
CMAKE=/software/chimica2/tools/cmake/cmake-3.31.0-gcc-14.2.0/bin/cmake
LIB=/software/chimica2/libraries
export PATH=$GCC/bin:/software/chimica2/tools/binutils/binutils-2.40-gcc-9.2.0/bin:$PATH
export LD_LIBRARY_PATH=$GCC14/lib64:$GCC/lib:$GCC/lib64:/software/chimica2/tools/binutils/binutils-2.40-gcc-9.2.0/lib:/software/chimica2/libraries/mpfr/mpfr-4.2.1-gcc-12.2.0/lib/:/software/chimica2/libraries/isl/isl-0.24/lib/:${LD_LIBRARY_PATH:-}
export MKLROOT=$LIB/intel/oneapi/mkl/2025.3
export CC=$GCC/bin/gcc CXX=$GCC/bin/g++ FC=$GCC/bin/gfortran
BOOST=$LIB/boost/boost-1.85.0-gcc-13.2.0
EIGEN=$LIB/eigen/eigen-3.4.0-gcc-13.2.0/include/eigen3
CONFIG=$LIB/libconfig/libconfig-1.7.3-gcc-11.2.0

[[ -f $root/OpenSMOKEppSolvers/CMakeLists.txt ]] || { echo "no $root/OpenSMOKEppSolvers"; exit 1; }
[[ -d $root/OpenSMOKEpp/source ]] || { echo "no $root/OpenSMOKEpp/source"; exit 1; }

$CMAKE -S "$root/OpenSMOKEppSolvers" -B "$root/build" -DCMAKE_BUILD_TYPE=Release \
  -DOPENSMOKE_USE_MKL=ON -DBLA_VENDOR=Intel10_64lp -DBLA_STATIC=ON -DBLAS_DIR=$MKLROOT \
  -DBoost_ROOT=$BOOST -DBoost_NO_SYSTEM_PATHS=ON -DEIGEN3_INCLUDE_DIR=$EIGEN \
  -DOpenSMOKEpp_INCLUDE_DIR="$root/OpenSMOKEpp/source" \
  -DCONFIG++_INCLUDE_DIR=$CONFIG/include -DCONFIG++_LIBRARY=$CONFIG/lib64/libconfig++.a \
  > "$root/build.configure.log" 2>&1 \
  || { echo "configure failed: $root/build.configure.log"; tail -30 "$root/build.configure.log"; exit 1; }
grep -E "MKL_LIBRARIES|Boost_INCLUDE_DIRS|OpenSmoke\+\+  |CONFIG\+\+_LIBRARY" "$root/build.configure.log" || true
$CMAKE --build "$root/build" --target OpenSMOKEpp_BatchReactor.sh -j $jobs > "$root/build.build.log" 2>&1 \
  || { echo "build failed: $root/build.build.log"; tail -30 "$root/build.build.log"; exit 1; }
grep -o "OPENSMOKE_USE_MKL=[01]" "$root/build/CMakeFiles/OpenSMOKEpp_BatchReactor.sh.dir/flags.make" | sort -u
grep -o "\-O3" "$root/build/CMakeFiles/OpenSMOKEpp_BatchReactor.sh.dir/flags.make" | sort -u
ls -la "$root/build/OpenSMOKEpp_BatchReactor.sh"
echo BUILD_OPENSMOKE_CLUSTER_DONE
