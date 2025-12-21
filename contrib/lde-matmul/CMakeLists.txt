cmake_minimum_required(VERSION 4.1.2)

project(matmulKernel)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_OPTIMIZE_DEPENDENCIES 1)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

add_library(matmulKernel SHARED kernel.cpp)
target_include_directories(matmulKernel PRIVATE ${DAPHNE}/src/)
target_compile_options(matmulKernel PRIVATE -O3 -mavx2)
