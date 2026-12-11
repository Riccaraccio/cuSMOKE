# Environment for building and running the Zero-RK comparison on the bovisa
# cluster (BUILD.md, "Cluster"); source it. The same as build_zerork_cluster.sh:
# gcc 13.2 (needs ISL and MPFR to run), Open MPI 4.1.8 with its wrappers on
# gcc 13.2, gcc 14's libstdc++ first (cmake 3.31 needs it; it runs gcc 13's
# code), cmake 3.31, MKL 2025.3.
GCC=/software/chimica2/tools/gcc/gcc-13.2.0
GCC14=/software/chimica2/tools/gcc/gcc-14.2.0
OMPI=/software/chimica2/libraries/openmpi/openmpi-4.1.8-gcc-12.5.0
export PATH=$GCC/bin:/software/chimica2/tools/binutils/binutils-2.40-gcc-9.2.0/bin:$OMPI/bin:$PATH
export LD_LIBRARY_PATH=$GCC14/lib64:$GCC/lib:$GCC/lib64:/software/chimica2/tools/binutils/binutils-2.40-gcc-9.2.0/lib:/software/chimica2/libraries/mpfr/mpfr-4.2.1-gcc-12.2.0/lib/:/software/chimica2/libraries/isl/isl-0.24/lib/:$OMPI/lib:${LD_LIBRARY_PATH:-}
export OMPI_CC=$GCC/bin/gcc OMPI_CXX=$GCC/bin/g++ OMPI_FC=$GCC/bin/gfortran
export CC=$GCC/bin/gcc CXX=$GCC/bin/g++ FC=$GCC/bin/gfortran
export MKLROOT=/software/chimica2/libraries/intel/oneapi/mkl/2025.3
CMAKE=/software/chimica2/tools/cmake/cmake-3.31.0-gcc-14.2.0/bin/cmake
