# Zero-RK comparison tools, a project of their own (no CUDA, no OpenSMOKE++):
#   cmake -S bench/zerork -B build-zerork -DZERORK_ROOT=$HOME/opt/zerork-cpu
#   cmake --build build-zerork
cmake_minimum_required(VERSION 3.18)
project(cusmoke_zerork LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(ZERORK_ROOT "$ENV{ZERORK_ROOT}" CACHE PATH "Zero-RK install prefix")
if(NOT EXISTS "${ZERORK_ROOT}/include/zerork_cfd_plugin.h")
  message(FATAL_ERROR "no Zero-RK at ZERORK_ROOT='${ZERORK_ROOT}'")
endif()
# A Zero-RK built with ENABLE_GPU installs both plugins; the CPU one ignores
# the gpu option, so take the GPU one when it is there.
find_library(ZERORK_CFD_PLUGIN NAMES zerork_cfd_plugin_gpu zerork_cfd_plugin
             PATHS "${ZERORK_ROOT}/lib" "${ZERORK_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
message(STATUS "Zero-RK plugin: ${ZERORK_CFD_PLUGIN}")
find_package(MPI REQUIRED COMPONENTS CXX)  # the plugin is built with MPI

add_executable(zerork_batch zerork_batch.cpp)
target_include_directories(zerork_batch PRIVATE "${ZERORK_ROOT}/include"
                                                "${CMAKE_CURRENT_SOURCE_DIR}/../../tests")
target_link_libraries(zerork_batch PRIVATE "${ZERORK_CFD_PLUGIN}" MPI::MPI_CXX)
set_target_properties(zerork_batch PROPERTIES BUILD_RPATH "${ZERORK_ROOT}/lib"
                                              INSTALL_RPATH "${ZERORK_ROOT}/lib")
