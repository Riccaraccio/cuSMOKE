# cuSMOKE — GPU batch chemistry for OpenSMOKE++ (Phase 1: standalone library)
#
# Configure (always point CMake at the toolkit explicitly; it cannot see shell aliases):
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
#         -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc
#   cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# Other GPUs: override the architecture list, e.g.
#   -DCMAKE_CUDA_ARCHITECTURES="75;80-real;86-real;89-real;90"   (guide ch. 13)
cmake_minimum_required(VERSION 3.24)
project(cuSMOKE LANGUAGES C CXX)  # C: the C API test (tests/test_capi.c)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# --- CUDA: enable *before* any target is created (guide ch. 12 §2.2) ---------
# Phase 1 is a standalone GPU library, so CUDA is required here. The optional
# backend switch (OPENSMOKE_USE_CUDA) belongs in the flame solver's build.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)       # a -D on the command line wins
  set(CMAKE_CUDA_ARCHITECTURES 75)             # reference machine: GTX 1650 Ti
endif()
enable_language(CUDA)
# Put -I flags directly in compile_commands.json instead of an nvcc
# --options-file, which clangd cannot read. Must come after enable_language,
# which sets it to ON for nvcc.
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)         # depend on the driver only
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Catch the silent fallback to Ubuntu's /usr/bin/nvcc (guide ch. 12 §2.3).
message(STATUS "cuSMOKE: nvcc ${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}")
message(STATUS "cuSMOKE: CUDA architectures ${CMAKE_CUDA_ARCHITECTURES}")

# Flags shared by every cuSMOKE target. Never add --use_fast_math here (ch. 5).
add_library(cusmoke_flags INTERFACE)
target_compile_options(cusmoke_flags INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
target_include_directories(cusmoke_flags INTERFACE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(cusmoke_flags INTERFACE CUDA::cudart_static)

add_library(cusmoke STATIC src/BatchState.cu src/MechanismView.cu src/ThermoView.cu
                           src/Kinetics.cu src/Reactor.cu src/Jacobian.cu
                           src/JacobianPattern.cpp src/LuScheduleView.cu
                           src/LUFactor.cu src/RoswBatch.cu
                           src/WarpStateTables.cu src/WarpBatch.cu
                           src/TransportView.cu src/Transport.cu)
target_link_libraries(cusmoke PUBLIC cusmoke_flags)
# Position-independent, so that the shared C API library (cusmoke_c) can link it.
set_target_properties(cusmoke PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Internal headers (BatchState.cuh, ...). PRIVATE: they include CUDA headers and
# are not part of the CUDA-free public interface in include/cusmoke/.
target_include_directories(cusmoke PRIVATE ${PROJECT_SOURCE_DIR}/src)

# --- OpenSMOKE++ adapter (optional) -------------------------------------------
# The core library never depends on OpenSMOKE++. With the option ON, the
# header-only adapter src/opensmoke/MechanismFromOpenSMOKE.h and the tests that
# use OpenSMOKE++ as reference are available. Point -DOpenSMOKEpp_ROOT (or the
# environment variable of the same name) at the checkout containing source/.
option(CUSMOKE_WITH_OPENSMOKE "Build the OpenSMOKE++ adapter and reference tests" ON)
if(CUSMOKE_WITH_OPENSMOKE)
  find_path(OpenSMOKEpp_INCLUDE_DIR OpenSMOKE_Definitions.h
            HINTS ${OpenSMOKEpp_ROOT} ENV OpenSMOKEpp_ROOT
            PATH_SUFFIXES source)
  if(NOT OpenSMOKEpp_INCLUDE_DIR)
    message(FATAL_ERROR "cuSMOKE: OpenSMOKE++ not found. Set OpenSMOKEpp_ROOT to the "
                        "checkout containing source/, or configure with "
                        "-DCUSMOKE_WITH_OPENSMOKE=OFF.")
  endif()
  find_package(Eigen3 REQUIRED NO_MODULE)
  find_package(Boost REQUIRED COMPONENTS filesystem regex)
  message(STATUS "cuSMOKE: OpenSMOKE++ headers at ${OpenSMOKEpp_INCLUDE_DIR}")

  add_library(opensmoke INTERFACE)
  # SYSTEM: silence warnings from OpenSMOKE++/Eigen/Boost headers.
  target_include_directories(opensmoke SYSTEM INTERFACE ${OpenSMOKEpp_INCLUDE_DIR})
  target_link_libraries(opensmoke INTERFACE Eigen3::Eigen Boost::headers
                        Boost::filesystem Boost::regex)
  # TransportPropertiesMap_CHEMKIN::Test trips -Wmaybe-uninitialized, reported
  # at an inlined libstdc++ location that SYSTEM does not cover.
  target_compile_options(opensmoke INTERFACE
                         $<$<COMPILE_LANGUAGE:CXX>:-Wno-maybe-uninitialized>)

  # Optional: OpenSMOKE++ with MKL, as production OpenSMOKE++ builds use it. Its
  # rate constants then use MKL's vectorized exp (vdExp), so the CPU side of the
  # tests and of bench_kinetics matches what a solver actually runs. Point
  # MKL_ROOT (or the MKLROOT environment variable) at the folder with include/.
  option(CUSMOKE_OPENSMOKE_MKL "Compile OpenSMOKE++ with OPENSMOKE_USE_MKL=1" OFF)
  if(CUSMOKE_OPENSMOKE_MKL)
    set(MKL_ROOT "$ENV{MKLROOT}" CACHE PATH "Intel MKL root (contains include/ and lib/)")
    find_path(MKL_INCLUDE_DIR mkl.h HINTS ${MKL_ROOT} PATH_SUFFIXES include REQUIRED)
    set(mkl_libs)
    foreach(lib mkl_intel_lp64 mkl_sequential mkl_core)
      find_library(MKL_LIB_${lib} ${lib} HINTS ${MKL_ROOT} PATH_SUFFIXES lib/intel64 lib REQUIRED)
      list(APPEND mkl_libs ${MKL_LIB_${lib}})
    endforeach()
    target_compile_definitions(opensmoke INTERFACE OPENSMOKE_USE_MKL=1)
    target_include_directories(opensmoke SYSTEM INTERFACE ${MKL_INCLUDE_DIR})
    target_link_libraries(opensmoke INTERFACE ${mkl_libs} pthread m dl)
    message(STATUS "cuSMOKE: OpenSMOKE++ with MKL from ${MKL_INCLUDE_DIR}")
  endif()

  # Header-only on purpose: OpenSMOKE++ defines non-inline functions in its
  # headers, so it may be included in only one translation unit per executable
  # (a compiled adapter library would collide with the consumer's own include).
  add_library(cusmoke_opensmoke INTERFACE)
  target_link_libraries(cusmoke_opensmoke INTERFACE cusmoke opensmoke)

  # M4.3 C API (include/cusmoke/cusmoke.h, docs/capi.md): libcusmoke_c.so, for
  # Basilisk (qcc) and any C or C++ program. Shared, and exporting only the
  # cusmoke_* functions: its OpenSMOKE++ (one translation unit), Boost, cuSMOKE
  # and static CUDA runtime stay hidden, so it loads next to the OpenSMOKE++
  # interface the program already links.
  add_library(cusmoke_c SHARED src/capi/cusmoke_capi.cpp)
  target_link_libraries(cusmoke_c PRIVATE cusmoke opensmoke)
  target_include_directories(cusmoke_c PUBLIC ${PROJECT_SOURCE_DIR}/include
                                       PRIVATE ${PROJECT_SOURCE_DIR}/src)
  set_target_properties(cusmoke_c PROPERTIES CXX_VISIBILITY_PRESET hidden
                                             VISIBILITY_INLINES_HIDDEN ON)
  target_link_options(cusmoke_c PRIVATE -Wl,--exclude-libs,ALL -Wl,--no-undefined
                      -Wl,--version-script=${PROJECT_SOURCE_DIR}/src/capi/cusmoke_c.map)
  set_target_properties(cusmoke_c PROPERTIES
                        LINK_DEPENDS ${PROJECT_SOURCE_DIR}/src/capi/cusmoke_c.map)
else()
  message(STATUS "cuSMOKE: OpenSMOKE++ adapter and reference tests disabled")
endif()

# --- SUNDIALS (optional, Phase 3) ---------------------------------------------
# CVODE with NVECTOR_CUDA for the batched integrator. Needs SUNDIALS >= 7 built
# with CUDA, 32-bit indices (SUNMatrix_cuSparse requires them) and static
# libraries, so that every executable links one static CUDA runtime, the one
# cusmoke_flags already brings. Recipe: docs/sundials.md. Point -DSUNDIALS_ROOT
# (or the environment variable of that name) at the install prefix.
option(CUSMOKE_USE_SUNDIALS "Build the SUNDIALS CVODE integration (Phase 3)" OFF)
if(CUSMOKE_USE_SUNDIALS)
  # nvecserial, sunmatrixdense, sunlinsoldense: the CPU reference (M3.2).
  set(sundials_components cvode nveccuda sunlinsolspgmr sunmatrixcusparse sunlinsolcusolversp
                          nvecserial sunmatrixdense sunlinsoldense)
  find_package(SUNDIALS 7 CONFIG REQUIRED COMPONENTS ${sundials_components})
  add_library(cusmoke_sundials INTERFACE)
  foreach(c ${sundials_components})
    if(NOT TARGET SUNDIALS::${c}_static)
      message(FATAL_ERROR "cuSMOKE: SUNDIALS at ${SUNDIALS_DIR} has no static ${c}. "
                          "Rebuild it with BUILD_STATIC_LIBS=ON (docs/sundials.md).")
    endif()
    target_link_libraries(cusmoke_sundials INTERFACE SUNDIALS::${c}_static)
  endforeach()
  target_link_libraries(cusmoke_sundials INTERFACE cusmoke_flags)
  message(STATUS "cuSMOKE: SUNDIALS ${SUNDIALS_VERSION} from ${SUNDIALS_DIR}")

  # M3.3 option A: one CVODE over the whole batch on the GPU (src/CvodeBatch.h).
  add_library(cusmoke_cvode STATIC src/CvodeBatch.cu src/SunLinSolLu.cu)
  target_link_libraries(cusmoke_cvode PUBLIC cusmoke cusmoke_sundials)
  target_include_directories(cusmoke_cvode PRIVATE ${PROJECT_SOURCE_DIR}/src)
else()
  message(STATUS "cuSMOKE: SUNDIALS integration disabled (CUSMOKE_USE_SUNDIALS=OFF)")
endif()

# --- Tests --------------------------------------------------------------------
enable_testing()

add_executable(test_smoke tests/test_smoke.cu)
target_link_libraries(test_smoke PRIVATE cusmoke_flags)
add_test(NAME smoke COMMAND test_smoke)

# M1.1: host -> device -> kernel -> host round trip through BatchState/BatchView.
# Tests the internal classes directly, so it also sees src/.
add_executable(test_roundtrip tests/test_roundtrip.cu)
target_link_libraries(test_roundtrip PRIVATE cusmoke)
target_include_directories(test_roundtrip PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME roundtrip COMMAND test_roundtrip)

# block_size_for (src/LaunchConfig.cuh): the cached block equals an uncached
# computation, per kernel instance, with the cache filled from several threads.
find_package(Threads REQUIRED)
add_executable(test_launch_config tests/test_launch_config.cu)
target_link_libraries(test_launch_config PRIVATE cusmoke_flags Threads::Threads)
target_include_directories(test_launch_config PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME launch_config COMMAND test_launch_config)

# M3.0: CVODE + NVECTOR_CUDA on a stiff linear batch with an exact solution,
# matrix-free (SPGMR) and with cuSolverSp batched QR. Tests the toolchain only.
if(CUSMOKE_USE_SUNDIALS)
  add_executable(test_sundials tests/test_sundials.cu)
  target_link_libraries(test_sundials PRIVATE cusmoke_sundials)
  target_include_directories(test_sundials PRIVATE ${PROJECT_SOURCE_DIR}/src)
  # 8 states: the matrix-free run costs ~1.4 ms per GMRES iteration on the
  # laptop whatever the batch size, and its iterations grow with the batch
  # (5.5 s at 8 states, 40 s at the default 1000). Run it by hand for more.
  add_test(NAME sundials COMMAND test_sundials 8)
endif()

# Test helpers: read device tables back through a kernel (tests/table_check.h);
# evaluate species thermo on the GPU (tests/thermo_eval.h); run the kinetics
# kernel from host arrays (tests/kinetics_eval.h, needs the cusmoke library).
add_library(cusmoke_testutil STATIC tests/table_check.cu tests/thermo_eval.cu
                                    tests/kinetics_eval.cu)
target_link_libraries(cusmoke_testutil PUBLIC cusmoke_flags PRIVATE cusmoke)
target_include_directories(cusmoke_testutil PUBLIC ${PROJECT_SOURCE_DIR}/src
                                                   ${PROJECT_SOURCE_DIR}/tests)

# M3.2: compare the end states of two batch datasets (tests/batch_dataset.h,
# docs/reference.md). Needs neither OpenSMOKE++ nor SUNDIALS.
add_executable(compare_batch tests/compare_batch.cpp)
target_link_libraries(compare_batch PRIVATE cusmoke_flags)

# M3.4 plumbing: Jacobian pattern, minimum-degree ordering, symbolic LU and
# elimination schedule (src/JacobianPattern.h), on a hand-written mechanism
# and on random matrices against dense LU. Needs neither OpenSMOKE++ nor a GPU.
add_executable(test_jacobian_pattern tests/test_jacobian_pattern.cpp)
target_link_libraries(test_jacobian_pattern PRIVATE cusmoke)
target_include_directories(test_jacobian_pattern PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                         ${PROJECT_SOURCE_DIR}/tests)
add_test(NAME jacobian_pattern COMMAND test_jacobian_pattern)

# M3.6 plumbing: the order of the user's CPU Rosenbrock-W step
# (tests/rosw_method.h) on the Kaps problem, with exact, perturbed, frozen and
# zero Jacobians, and one adaptive run (docs/rosenbrock.md). Needs neither
# OpenSMOKE++ nor a GPU. Exit 77 (skipped) if rosw_method.h is not implemented.
add_executable(test_rosw_order tests/test_rosw_order.cpp)
target_link_libraries(test_rosw_order PRIVATE cusmoke)
target_include_directories(test_rosw_order PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                   ${PROJECT_SOURCE_DIR}/tests)
add_test(NAME rosw_order COMMAND test_rosw_order)
set_tests_properties(rosw_order PROPERTIES SKIP_RETURN_CODE 77)

# M1.2: Mechanism on a hand-written mechanism: round trip and every validation rule.
add_executable(test_mechanism tests/test_mechanism.cpp)
target_link_libraries(test_mechanism PRIVATE cusmoke cusmoke_testutil)
add_test(NAME mechanism COMMAND test_mechanism)

# M1.3: Thermo on hand-written tables: round trip and every validation rule.
add_executable(test_thermo tests/test_thermo.cpp)
target_link_libraries(test_thermo PRIVATE cusmoke cusmoke_testutil)
add_test(NAME thermo COMMAND test_thermo)

# Tests on real mechanisms through the OpenSMOKE++ adapter. Each takes a
# preprocessed mechanism folder (tests/kinetics/<mech>/kinetics-compiled) as argv[1]:
#   M1.2 test_mechload      mechanism tables, against OpenSMOKE++'s interface
#   M1.3 test_thermoload    species thermo, against the ThermodynamicsMap
#   M1.4-M1.5 test_kineticsload  GPU q, wdot and Q against OpenSMOKE++ on
#        randomized states (optional argv[2]: number of states, default 1000)
#   M3.1 test_reactor_rhs  GPU reactor RHS against a CPU reference on
#        OpenSMOKE++, states with T and Y outside the clamp (optional argv[2])
# With SUNDIALS also (docs/reference.md):
#   M3.2 make_reference    CPU reference datasets (serial CVODE per state); as
#        tests, small batches of CUSMOKE_REFERENCE_MECHANISMS into
#        build/reference/, with an element-conservation check
#   M3.3 test_cvode_batch  option A (one CVODE over the batch, GPU) against them
#   M3.6 test_rosw_cpu     the user's CPU Rosenbrock-W (tests/rosw_method.h)
#        against them, step counts against serial CVODE (docs/rosenbrock.md)
#   M3.6 test_rosw_batch   option C on the GPU against them and the CPU twin
if(CUSMOKE_WITH_OPENSMOKE)
  find_package(OpenMP COMPONENTS CXX)
  foreach(t mechload thermoload kineticsload)
    add_executable(test_${t} tests/test_${t}.cpp)
    target_link_libraries(test_${t} PRIVATE cusmoke_opensmoke cusmoke_testutil)
  endforeach()
  # M3.4 test_jacobian_fd   Jacobian pattern against a finite-difference
  #      Jacobian, LU fill and FLOPs, the fixed-pattern LU without pivoting
  #      against Eigen (optional --states N, --mtx DIR for check_lu_fill.py)
  add_executable(test_jacobian_fd tests/test_jacobian_fd.cpp)
  target_link_libraries(test_jacobian_fd PRIVATE cusmoke_opensmoke)
  target_include_directories(test_jacobian_fd PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                      ${PROJECT_SOURCE_DIR}/tests)
  # M3.4 test_jacobian      device Jacobian against the finite-difference one
  #      (optional --states N, --dataset FILE, --tol X)
  add_executable(test_jacobian tests/test_jacobian.cpp tests/jacobian_eval.cu)
  target_link_libraries(test_jacobian PRIVATE cusmoke_opensmoke cusmoke_testutil)
  # M3.5 test_lu            device LU of I - gamma J against the CPU LU by the
  #      same schedule and a dense solve (optional --states N, --dataset FILE, --tol X,
  #      --check-the-check: CPU variants in place of the device, no GPU LU needed)
  add_executable(test_lu tests/test_lu.cpp tests/lu_eval.cu)
  target_link_libraries(test_lu PRIVATE cusmoke_opensmoke cusmoke_testutil)
  # Option A warp-per-state kernels (WarpBatch, src/WarpBatch.cuh) against the
  #      thread-per-state ones: RHS (with and without radiation), J, LU, at
  #      8, 16 and 32 lanes per state (optional --states N, --dataset FILE,
  #      --lanes G, --tol X, --time R --n N to time both sides)
  add_executable(test_warp_batch tests/test_warp_batch.cpp tests/warp_batch_eval.cu)
  target_link_libraries(test_warp_batch PRIVATE cusmoke_opensmoke cusmoke_testutil)
  add_executable(test_reactor_rhs tests/test_reactor_rhs.cpp tests/rhs_eval.cu)
  target_link_libraries(test_reactor_rhs PRIVATE cusmoke_opensmoke cusmoke_testutil)
  # M3.6 test_rosw_batch    option C on the GPU (rosw_batch, src/RoswBatch.h,
  #      the user's kernel) against a reference dataset and, state by state,
  #      against the CPU twin (tests/rosw_twin.h). Needs no SUNDIALS itself;
  #      its ctests need the reference datasets (docs/rosenbrock.md, "GPU test")
  # M4.3 test_capi          the C API from plain C99 (pedantic, -Werror: the
  #      header is C and CUDA-free): errors, species, mass and energy balance,
  #      workspace growth, bit-identical cells, NULL rho/cp
  add_executable(test_capi tests/test_capi.c)
  target_link_libraries(test_capi PRIVATE cusmoke_c m)
  set_target_properties(test_capi PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
                                             C_EXTENSIONS OFF)
  target_compile_options(test_capi PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # M4.3 test_capi_dataset  the C API on a reference dataset (end states in
  #      tolerance units, as test_rosw_batch; --same FILE: bit for bit against
  #      another run, e.g. test_rosw_batch --out). Links cusmoke_c only
  add_executable(test_capi_dataset tests/test_capi_dataset.cpp)
  target_link_libraries(test_capi_dataset PRIVATE cusmoke_c)
  target_include_directories(test_capi_dataset PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  # Phase 2 test_capi_sources  cusmoke_source_terms (the flame's chemistry)
  #      against OpenSMOKE++ on flame-like states, warp and thread kernels.
  #      Links libcusmoke_c.so next to its own OpenSMOKE++, as the flame does
  add_executable(test_capi_sources tests/test_capi_sources.cpp)
  target_link_libraries(test_capi_sources PRIVATE cusmoke_c opensmoke)
  target_include_directories(test_capi_sources PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                       ${PROJECT_SOURCE_DIR}/tests)
  # Phase 2 test_transport  cusmoke_transport_properties (the flame's transport)
  #      against OpenSMOKE++'s TransportPropertiesMap_CHEMKIN on flame-like
  #      states, and the matrix path bit for bit against the per-state path
  add_executable(test_transport tests/test_transport.cpp)
  target_link_libraries(test_transport PRIVATE cusmoke_c opensmoke)
  target_include_directories(test_transport PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  add_executable(test_rosw_batch tests/test_rosw_batch.cpp)
  target_link_libraries(test_rosw_batch PRIVATE cusmoke_opensmoke)
  target_include_directories(test_rosw_batch PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                     ${PROJECT_SOURCE_DIR}/tests)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(test_rosw_batch PRIVATE OpenMP::OpenMP_CXX)
  endif()
  # M3.9 cusmoke_batchreactor: a parametric sweep of batch reactors (T0, P,
  #      phi) on the GPU with option C, from an OpenSMOKE++ BatchReactor input,
  #      ignition delays and final states in OpenSMOKE++'s formats
  #      (apps/batchreactor.cpp, docs/batchreactor.md). Needs no SUNDIALS
  add_executable(cusmoke_batchreactor apps/batchreactor.cpp)
  target_link_libraries(cusmoke_batchreactor PRIVATE cusmoke_opensmoke)
  target_include_directories(cusmoke_batchreactor PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                          ${PROJECT_SOURCE_DIR}/tests)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(cusmoke_batchreactor PRIVATE OpenMP::OpenMP_CXX)
  endif()
  # ctest batchreactor_<mech>: 2 phi x 2 P x 3 T0 (tests/batchreactor.dic.in);
  # the GPU's ignition delays must match the CPU twin's on the same intervals
  # (--engine both, relative 1e-6; measured 7e-15 to 9e-14 on H2/CO)
  foreach(mech hydrogen gri30)
    set(BR_KINETICS ${PROJECT_SOURCE_DIR}/tests/kinetics/${mech}/kinetics-compiled)
    if(EXISTS ${BR_KINETICS}/kinetics.xml)
      if(mech STREQUAL "hydrogen")
        set(BR_FUEL H2)
        set(BR_T_MIN 1000)
        set(BR_T_MAX 1300)
        set(BR_END_TIME 0.005)
      else()
        set(BR_FUEL CH4)
        set(BR_T_MIN 1400)
        set(BR_T_MAX 1700)
        set(BR_END_TIME 0.02)
      endif()
      set(BR_OUTPUT ${CMAKE_BINARY_DIR}/batchreactor/${mech})
      configure_file(tests/batchreactor.dic.in ${CMAKE_BINARY_DIR}/batchreactor/${mech}.dic @ONLY)
      add_test(NAME batchreactor_${mech}
               COMMAND cusmoke_batchreactor --input ${CMAKE_BINARY_DIR}/batchreactor/${mech}.dic
                       --engine both --tol 1e-6 --threads 4)
      # Variable rho and cp: the GPU integrates each case over its own interval
      # (rosw_batch's dt_per_state) instead of rho / w.
      add_test(NAME batchreactor_variable_${mech}
               COMMAND cusmoke_batchreactor --input ${CMAKE_BINARY_DIR}/batchreactor/${mech}.dic
                       --engine both --tol 1e-6 --threads 4 --properties variable
                       --output ${BR_OUTPUT}_variable)
    endif()
  endforeach()
  # Analytic integrator test (docs/analytic.md): batches of the toy mechanism
  #      tests/kinetics/analytic with their exact end states, as datasets
  add_executable(make_analytic tests/make_analytic.cpp)
  target_link_libraries(make_analytic PRIVATE cusmoke_opensmoke)
  target_include_directories(make_analytic PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                   ${PROJECT_SOURCE_DIR}/tests)
  if(CUSMOKE_USE_SUNDIALS)
    file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/reference)
    add_executable(make_reference tests/make_reference.cpp)
    target_link_libraries(make_reference PRIVATE opensmoke cusmoke_sundials)
    target_include_directories(make_reference PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                      ${PROJECT_SOURCE_DIR}/tests)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(make_reference PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(test_cvode_batch tests/test_cvode_batch.cpp)
    target_link_libraries(test_cvode_batch PRIVATE cusmoke_opensmoke cusmoke_cvode
                                                   cusmoke_testutil)
    add_executable(test_rosw_cpu tests/test_rosw_cpu.cpp)
    target_link_libraries(test_rosw_cpu PRIVATE cusmoke_opensmoke cusmoke_sundials)
    target_include_directories(test_rosw_cpu PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                     ${PROJECT_SOURCE_DIR}/tests)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(test_rosw_cpu PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endif()

  # One test per program and mechanism, named <program>_<mechanism>. Mechanisms
  # whose preprocessed folder is missing are skipped: the large CRECK outputs
  # are not in git (.gitignore); rerun the OpenSMOKE++ preprocessor in their
  # folder to get them (input.dic is there).
  set(CUSMOKE_TEST_MECHANISMS hydrogen gri30 creck2003_c1c3_ht_114
                              creck2003_tot_ht_368 creck2003_tot_ht_lt_soot_nox_621)
  # Reference datasets in ctest: seconds each for these two, 200 states per
  # batch. CRECK 114 takes minutes (docs/reference.md): run it by hand.
  set(CUSMOKE_REFERENCE_MECHANISMS hydrogen gri30)
  # Largest error test_cvode_batch accepts, in units of its tolerance, per
  # batch: 10x the worst of OpenSMOKE++'s own BDF solver at rtol 1e-8 on
  # these batches (docs/reference.md, "How accurate an integrator can be").
  # Near ignition the global error is far above the local tolerance for any
  # integrator; these limits catch failures, not small inaccuracies.
  # Cold is set by option A instead: one CVODE judges the batch with a WRMS
  # norm over all n(ns+1) components, so one state can reach ~sqrt(n(ns+1))
  # (66 for 200 H2/CO states) while the norm passes. Measured 53 at rtol 1e-7
  # (HO2 on the hottest cold states), 47 at 1e-8, 30 at 1e-9.
  set(cvode_max_cold 100)
  set(cvode_max_ignition 6e5)
  set(cvode_max_burning 3e3)
  set(cvode_max_mixed 6e4)
  # test_rosw_cpu and test_rosw_batch, at the same tolerances: 10x the largest
  # error of the CPU Rosenbrock-W on these batches (2026-11-10, FixedMW
  # Jacobian; H2/CO and GRI: ignition 6.7e2 and 55, burning 2.3 and 27, mixed
  # 63 and 1.8). Cold is the tolerance itself: per-state step control has no
  # batch norm to hide a state in (measured 8.6e-3 and 2.2e-4).
  set(rosw_max_cold 1)
  set(rosw_max_ignition 7e3)
  set(rosw_max_burning 3e2)
  set(rosw_max_mixed 7e2)
  foreach(mech ${CUSMOKE_TEST_MECHANISMS})
    set(dir ${PROJECT_SOURCE_DIR}/tests/kinetics/${mech}/kinetics-compiled)
    if(EXISTS ${dir}/kinetics.xml)
      foreach(t mechload thermoload kineticsload)
        add_test(NAME ${t}_${mech} COMMAND test_${t} ${dir})
      endforeach()
      add_test(NAME reactor_rhs_${mech} COMMAND test_reactor_rhs ${dir})
      add_test(NAME jacobian_fd_${mech} COMMAND test_jacobian_fd ${dir})
      add_test(NAME jacobian_${mech} COMMAND test_jacobian ${dir})
      add_test(NAME lu_check_${mech} COMMAND test_lu ${dir} --check-the-check)
      add_test(NAME lu_${mech} COMMAND test_lu ${dir})
      add_test(NAME warp_batch_${mech} COMMAND test_warp_batch ${dir})
      add_test(NAME capi_${mech} COMMAND test_capi ${dir})
      add_test(NAME capi_sources_${mech} COMMAND test_capi_sources ${dir})
      add_test(NAME transport_${mech} COMMAND test_transport ${dir})
      if(CUSMOKE_USE_SUNDIALS AND mech IN_LIST CUSMOKE_REFERENCE_MECHANISMS)
        foreach(batch cold ignition burning mixed)
          set(ref ${CMAKE_BINARY_DIR}/reference/${mech}_${batch}.bin)
          add_test(NAME reference_${batch}_${mech}
                   COMMAND make_reference ${dir} ${batch} ${ref} --n 200)
          set_tests_properties(reference_${batch}_${mech} PROPERTIES
                               FIXTURES_SETUP reference_${batch}_${mech})
          # Option A with its default solver, the direct sparse LU (M3.5),
          # without the Y >= 0 constraint. SPGMR (--solver spgmr) has no
          # ctest: slower on every batch with chemistry and, since the RHS
          # lost its lower bound on Y, over the limit on H2/CO burning
          # (docs/cvode_batch.md).
          add_test(NAME cvode_batch_${batch}_${mech}
                   COMMAND test_cvode_batch ${dir} ${ref} --max ${cvode_max_${batch}})
          set_tests_properties(cvode_batch_${batch}_${mech} PROPERTIES
                               FIXTURES_REQUIRED reference_${batch}_${mech})
          # The default is WarpBatch (32 lanes); the thread-per-state kernels
          # on one batch.
          if(batch STREQUAL "ignition")
            add_test(NAME cvode_batch_thread_${batch}_${mech}
                     COMMAND test_cvode_batch ${dir} ${ref} --max ${cvode_max_${batch}} --lanes 0)
            set_tests_properties(cvode_batch_thread_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_${batch}_${mech})
          endif()
          # M3.6 CPU twin of option C, FixedMW Jacobian (the GPU kernel's).
          add_test(NAME rosw_cpu_${batch}_${mech}
                   COMMAND test_rosw_cpu ${dir} ${ref} --max ${rosw_max_${batch}})
          set_tests_properties(rosw_cpu_${batch}_${mech} PROPERTIES
                               FIXTURES_REQUIRED reference_${batch}_${mech}
                               SKIP_RETURN_CODE 77)
          # M3.6 option C on the GPU against the reference and the CPU twin.
          # Exits 77 (skipped) if rosw_batch reports rosw_not_implemented.
          add_test(NAME rosw_batch_${batch}_${mech}
                   COMMAND test_rosw_batch ${dir} ${ref} --max ${rosw_max_${batch}})
          set_tests_properties(rosw_batch_${batch}_${mech} PROPERTIES
                               FIXTURES_REQUIRED reference_${batch}_${mech}
                               SKIP_RETURN_CODE 77)
          # M4.3 the C API on the same batch, at the same limits.
          add_test(NAME capi_${batch}_${mech}
                   COMMAND test_capi_dataset ${dir} ${ref} --max ${rosw_max_${batch}})
          set_tests_properties(capi_${batch}_${mech} PROPERTIES
                               FIXTURES_REQUIRED reference_${batch}_${mech})
          # The same test with CPU stand-ins in place of the GPU: a correct
          # one must pass, one with a stale Jacobian fail. H2/CO batches with
          # chemistry, 50 states (the stale J takes up to 12x the steps).
          if(mech STREQUAL "hydrogen" AND (batch STREQUAL "ignition" OR batch STREQUAL "burning"))
            add_test(NAME rosw_batch_check_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${ref} --max ${rosw_max_${batch}}
                             --states 50 --check-the-check --jacobian-age 1)
            set_tests_properties(rosw_batch_check_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_${batch}_${mech}
                                 SKIP_RETURN_CODE 77)
          endif()
          # Jacobian age 1 (a fresh J every step) against the twin, and
          # Jacobian reuse (age 20, the default: the retry and the backoff of
          # rosw_method.h) thread-per-state (with the warp-shared refresh off:
          # the twin cannot do it), on the batches where reuse fails often.
          if(batch STREQUAL "burning")
            add_test(NAME rosw_batch_age1_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${ref} --max ${rosw_max_${batch}}
                             --jacobian-age 1)
            add_test(NAME rosw_batch_thread_reuse_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${ref} --max ${rosw_max_${batch}}
                             --jacobian-age 20 --share-jacobian 0 --warp 0)
            set_tests_properties(rosw_batch_age1_${batch}_${mech}
                                 rosw_batch_thread_reuse_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_${batch}_${mech}
                                 SKIP_RETURN_CODE 77)
          endif()
          # 16 lanes per state, which the automatic choice (8 on H2/CO, 32 on
          # GRI, warp_state::auto_lanes) never takes.
          if(batch STREQUAL "burning")
            add_test(NAME rosw_batch_lanes16_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${ref} --max ${rosw_max_${batch}} --lanes 16)
            set_tests_properties(rosw_batch_lanes16_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_${batch}_${mech}
                                 SKIP_RETURN_CODE 77)
          endif()
          # Thread-per-state at age 1, on the batches with the most steps.
          if(batch STREQUAL "ignition")
            add_test(NAME rosw_batch_thread_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${ref} --max ${rosw_max_${batch}} --warp 0
                             --jacobian-age 1)
            set_tests_properties(rosw_batch_thread_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_${batch}_${mech}
                                 SKIP_RETURN_CODE 77)
          endif()
          # Variable rho and cp (the sandbox's VARPROP, docs/layout.md,
          # "Variable rho and cp") on the batches where T moves over dt: the
          # same initial states, the reference with rho and cp per RHS call,
          # the CPU twin, option C and the C API against it (the GPU tests
          # read the mode from the dataset).
          if(batch STREQUAL "ignition" OR batch STREQUAL "burning")
            set(vref ${CMAKE_BINARY_DIR}/reference/${mech}_${batch}_variable.bin)
            add_test(NAME reference_variable_${batch}_${mech}
                     COMMAND make_reference ${dir} ${batch} ${vref} --n 200
                             --properties variable)
            set_tests_properties(reference_variable_${batch}_${mech} PROPERTIES
                                 FIXTURES_SETUP reference_variable_${batch}_${mech})
            add_test(NAME rosw_cpu_variable_${batch}_${mech}
                     COMMAND test_rosw_cpu ${dir} ${vref} --max ${rosw_max_${batch}})
            add_test(NAME rosw_batch_variable_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${vref} --max ${rosw_max_${batch}})
            add_test(NAME capi_variable_${batch}_${mech}
                     COMMAND test_capi_dataset ${dir} ${vref} --max ${rosw_max_${batch}})
            # The thread-per-state kernel too (the default above is the warp's).
            add_test(NAME rosw_batch_variable_thread_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${vref} --max ${rosw_max_${batch}}
                             --warp 0 --share-jacobian 0)
            set_tests_properties(rosw_cpu_variable_${batch}_${mech}
                                 rosw_batch_variable_${batch}_${mech}
                                 rosw_batch_variable_thread_${batch}_${mech}
                                 capi_variable_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_variable_${batch}_${mech}
                                 SKIP_RETURN_CODE 77)
          endif()
          # Optically thin radiation to 300 K surroundings (the sandbox's
          # opensmoke_optically_thin; docs/rosenbrock.md, "Radiation") on the
          # same batches: the reference with OpenSMOKE++'s kPlanckMix, the CPU
          # twin, option C (warp and thread) and the C API against it. Then
          # radiation with variable rho and cp, on burning.
          if(batch STREQUAL "ignition" OR batch STREQUAL "burning")
            set(rref ${CMAKE_BINARY_DIR}/reference/${mech}_${batch}_radiation.bin)
            add_test(NAME reference_radiation_${batch}_${mech}
                     COMMAND make_reference ${dir} ${batch} ${rref} --n 200 --radiation 300)
            set_tests_properties(reference_radiation_${batch}_${mech} PROPERTIES
                                 FIXTURES_SETUP reference_radiation_${batch}_${mech})
            add_test(NAME rosw_cpu_radiation_${batch}_${mech}
                     COMMAND test_rosw_cpu ${dir} ${rref} --max ${rosw_max_${batch}})
            add_test(NAME rosw_batch_radiation_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${rref} --max ${rosw_max_${batch}})
            add_test(NAME rosw_batch_radiation_thread_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${rref} --max ${rosw_max_${batch}}
                             --warp 0 --share-jacobian 0)
            add_test(NAME capi_radiation_${batch}_${mech}
                     COMMAND test_capi_dataset ${dir} ${rref} --max ${rosw_max_${batch}})
            set_tests_properties(rosw_cpu_radiation_${batch}_${mech}
                                 rosw_batch_radiation_${batch}_${mech}
                                 rosw_batch_radiation_thread_${batch}_${mech}
                                 capi_radiation_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_radiation_${batch}_${mech}
                                 SKIP_RETURN_CODE 77)
          endif()
          if(batch STREQUAL "burning")
            set(vrref ${CMAKE_BINARY_DIR}/reference/${mech}_${batch}_variable_radiation.bin)
            add_test(NAME reference_variable_radiation_${batch}_${mech}
                     COMMAND make_reference ${dir} ${batch} ${vrref} --n 200
                             --properties variable --radiation 300)
            set_tests_properties(reference_variable_radiation_${batch}_${mech} PROPERTIES
                                 FIXTURES_SETUP reference_variable_radiation_${batch}_${mech})
            add_test(NAME rosw_batch_variable_radiation_${batch}_${mech}
                     COMMAND test_rosw_batch ${dir} ${vrref} --max ${rosw_max_${batch}})
            add_test(NAME capi_variable_radiation_${batch}_${mech}
                     COMMAND test_capi_dataset ${dir} ${vrref} --max ${rosw_max_${batch}})
            set_tests_properties(rosw_batch_variable_radiation_${batch}_${mech}
                                 capi_variable_radiation_${batch}_${mech} PROPERTIES
                                 FIXTURES_REQUIRED reference_variable_radiation_${batch}_${mech}
                                 SKIP_RETURN_CODE 77)
          endif()
        endforeach()
      endif()
    else()
      message(STATUS "cuSMOKE: ${mech} not preprocessed, its tests are skipped")
    endif()
  endforeach()

  # Analytic integrator test (docs/analytic.md): 200 states of the toy
  # mechanism per batch with exact end states; options C and A at rtol 1e-5
  # and 1e-9 (atol scaled with it), each against a limit in tolerance units
  # that holds at both, so the error must shrink with the tolerance. Limits
  # are about 3x the measured largest errors (GTX 1650 Ti, 2026-11-20).
  # Option A on the runaway takes 12 s at 1e-5 and 39 s at 1e-9: 1e-5 only.
  set(analytic_dir ${PROJECT_SOURCE_DIR}/tests/kinetics/analytic/kinetics-compiled)
  set(analytic_rosw_max_chain1 40)
  set(analytic_rosw_max_chain2 5)
  set(analytic_rosw_max_chain3 5)
  set(analytic_rosw_max_runaway 50)
  set(analytic_cvode_max_chain1 400)
  set(analytic_cvode_max_chain2 60)
  set(analytic_cvode_max_chain3 35)
  set(analytic_cvode_max_runaway 20)
  if(EXISTS ${analytic_dir}/kinetics.xml)
    file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/analytic)
    foreach(batch chain1 chain2 chain3 runaway)
      set(ds ${CMAKE_BINARY_DIR}/analytic/${batch}.bin)
      add_test(NAME analytic_data_${batch}
               COMMAND make_analytic ${analytic_dir} ${batch} ${ds} --n 200)
      set_tests_properties(analytic_data_${batch} PROPERTIES FIXTURES_SETUP analytic_${batch})
      foreach(r 1e-5 1e-9)
        if(r STREQUAL "1e-5")
          set(tol --rtol 1e-5 --atol-Y 1e-10 --atol-T 1e-4)
        else()
          set(tol --rtol 1e-9 --atol-Y 1e-14 --atol-T 1e-8)
        endif()
        add_test(NAME analytic_rosw_${batch}_${r}
                 COMMAND test_rosw_batch ${analytic_dir} ${ds} ${tol}
                         --max ${analytic_rosw_max_${batch}})
        set_tests_properties(analytic_rosw_${batch}_${r} PROPERTIES
                             FIXTURES_REQUIRED analytic_${batch} SKIP_RETURN_CODE 77)
        if(CUSMOKE_USE_SUNDIALS AND NOT (batch STREQUAL "runaway" AND r STREQUAL "1e-9"))
          add_test(NAME analytic_cvode_${batch}_${r}
                   COMMAND test_cvode_batch ${analytic_dir} ${ds} ${tol}
                           --max ${analytic_cvode_max_${batch}})
          set_tests_properties(analytic_cvode_${batch}_${r} PROPERTIES
                               FIXTURES_REQUIRED analytic_${batch})
        endif()
      endforeach()
    endforeach()
  endif()

  # --- Benchmark (not a test): GPU formation_rates vs OpenSMOKE++ on the CPU,
  # serial and OpenMP. Usage and method: bench/bench_kinetics.cpp, bench/README.md.
  add_executable(bench_kinetics bench/bench_kinetics.cpp bench/bench_gpu.cu)
  target_link_libraries(bench_kinetics PRIVATE cusmoke_opensmoke)
  target_include_directories(bench_kinetics PRIVATE ${PROJECT_SOURCE_DIR}/src
                                                    ${PROJECT_SOURCE_DIR}/bench)
  target_compile_definitions(bench_kinetics PRIVATE
                             CUSMOKE_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
  if(OpenMP_CXX_FOUND)
    target_link_libraries(bench_kinetics PRIVATE OpenMP::OpenMP_CXX)
  else()
    message(STATUS "cuSMOKE: OpenMP not found, bench_kinetics times the CPU serially only")
  endif()
endif()
