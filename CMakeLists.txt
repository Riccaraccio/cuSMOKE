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
project(cuSMOKE LANGUAGES CXX)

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
                           src/Kinetics.cu)
target_link_libraries(cusmoke PUBLIC cusmoke_flags)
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

  # Header-only on purpose: OpenSMOKE++ defines non-inline functions in its
  # headers, so it may be included in only one translation unit per executable
  # (a compiled adapter library would collide with the consumer's own include).
  add_library(cusmoke_opensmoke INTERFACE)
  target_link_libraries(cusmoke_opensmoke INTERFACE cusmoke opensmoke)
else()
  message(STATUS "cuSMOKE: OpenSMOKE++ adapter and reference tests disabled")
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

# Test helpers: read device tables back through a kernel (tests/table_check.h);
# evaluate species thermo on the GPU (tests/thermo_eval.h); run the kinetics
# kernel from host arrays (tests/kinetics_eval.h, needs the cusmoke library).
add_library(cusmoke_testutil STATIC tests/table_check.cu tests/thermo_eval.cu
                                    tests/kinetics_eval.cu)
target_link_libraries(cusmoke_testutil PUBLIC cusmoke_flags PRIVATE cusmoke)
target_include_directories(cusmoke_testutil PUBLIC ${PROJECT_SOURCE_DIR}/src
                                                   ${PROJECT_SOURCE_DIR}/tests)

# M1.2: Mechanism on a hand-written mechanism: round trip and every validation rule.
add_executable(test_mechanism tests/test_mechanism.cpp)
target_link_libraries(test_mechanism PRIVATE cusmoke cusmoke_testutil)
add_test(NAME mechanism COMMAND test_mechanism)

# M1.3: Thermo on hand-written tables: round trip and every validation rule.
add_executable(test_thermo tests/test_thermo.cpp)
target_link_libraries(test_thermo PRIVATE cusmoke cusmoke_testutil)
add_test(NAME thermo COMMAND test_thermo)

# M1.2: load a mechanism (tests/kinetics/<mech>/kinetics-compiled) through the
# OpenSMOKE++ adapter. The folder is passed as argv[1]; add one add_test per mechanism.
if(CUSMOKE_WITH_OPENSMOKE)
  add_executable(test_mechload tests/test_mechload.cpp)
  target_link_libraries(test_mechload PRIVATE cusmoke_opensmoke cusmoke_testutil)
  add_test(NAME mechload
           COMMAND test_mechload ${PROJECT_SOURCE_DIR}/tests/kinetics/hydrogen/kinetics-compiled)

  # M1.3: species thermo tables of a mechanism through the adapter, against OpenSMOKE++.
  add_executable(test_thermoload tests/test_thermoload.cpp)
  target_link_libraries(test_thermoload PRIVATE cusmoke_opensmoke cusmoke_testutil)
  add_test(NAME thermoload
           COMMAND test_thermoload ${PROJECT_SOURCE_DIR}/tests/kinetics/hydrogen/kinetics-compiled)

  # M1.4-M1.5: GPU rates of progress, formation rates and heat release against
  # OpenSMOKE++ on randomized states. Optional argv[2]: number of states (1000).
  add_executable(test_kineticsload tests/test_kineticsload.cpp)
  target_link_libraries(test_kineticsload PRIVATE cusmoke_opensmoke cusmoke_testutil)
  add_test(NAME kineticsload
           COMMAND test_kineticsload ${PROJECT_SOURCE_DIR}/tests/kinetics/hydrogen/kinetics-compiled)
endif()
