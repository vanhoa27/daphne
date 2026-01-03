cmake_minimum_required(VERSION 4.1.2)

project(matmulKernel)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_OPTIMIZE_DEPENDENCIES 1)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

# set(DAPHNE "../../")
add_library(matmulKernel SHARED kernel.cpp)
add_library(gemm SHARED gemm/gemm.cpp)
add_library(gemv SHARED gemv/gemv.cpp)
add_library(syrk SHARED syrk/syrk.cpp)

target_include_directories(gemm PRIVATE ${DAPHNE}/src/ gemm/ /usr/local/include/)
target_include_directories(gemv PRIVATE ${DAPHNE}/src/ gemv/ /usr/local/include/)
target_include_directories(syrk PRIVATE ${DAPHNE}/src/ syrk/ /usr/local/include/)

# https://coffeebeforearch.github.io/2020/06/23/mmul.html
# https://stackoverflow.com/questions/72218980/gcc-v12-1-warning-about-serial-compilation
target_compile_options(gemm PRIVATE -O3 -mavx2 -march=native -mtune=native -flto=auto -fuse-linker-plugin)
target_compile_options(gemv PRIVATE -O3 -mavx2 -march=native -mtune=native -flto=auto -fuse-linker-plugin)
target_compile_options(syrk PRIVATE -O3 -mavx2 -march=native -mtune=native -flto=auto -fuse-linker-plugin)

target_include_directories(matmulKernel PRIVATE ${DAPHNE}/src/)
target_compile_options(matmulKernel PRIVATE -O3 -mavx2)
