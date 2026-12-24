cmake_minimum_required(VERSION 3.25.2)
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_OPTIMIZE_DEPENDENCIES 1)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

# matrix parameters, if defined -> passthrough to c(++) for macros
foreach(var LHS_ROWS RHS_COLS MAT_DIM MAT_COLS VEC_ROWS)
  if(DEFINED ${var})
    add_compile_definitions(${var}=${${var}})
  endif()
endforeach()


# MLIR extra deps
get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
if(DEFINED dialect_libs AND (NOT DEFINED NIX_BUILD))
  list(APPEND LIBS ${dialect_libs})
    message(STATUS "MLIR_DIALECT_LIBS is not defined")
endif()

# deps
list(APPEND LIBS
  DataStructures IO Util LLVMSupport
  MLIRParser MLIRDaphneInference
)

find_package(benchmark REQUIRED)
list(APPEND LIBS benchmark::benchmark)

# cblas
list(APPEND LIBS BLAS::BLAS)

# eigen
list(APPEND LIBS Eigen3::Eigen)

# openMP
find_package(OpenMP REQUIRED)
list(APPEND LIBS OpenMP::OpenMP_CXX)

# shared stuff
list(APPEND INCLUDES ${PROJECT_SOURCE_DIR}/contrib/lde-matmul/shared)

if(USE_PAPI)
  find_library(PAPI_LIB NAMES libpapi.so HINTS ${PROJECT_BINARY_DIR}/installed/lib REQUIRED)
  list(APPEND LIBS ${PAPI_LIB})
endif()

add_executable(gemv_bench gemv_bench.cpp)
add_executable(syrk_bench syrk_bench.cpp)
add_executable(gemm_bench gemm_bench.cpp)

target_link_libraries(gemv_bench PUBLIC ${LIBS})
target_include_directories(gemv_bench PUBLIC ${PROJECT_SOURCE_DIR}/contrib/lde-matmul/gemv ${INCLUDES})
target_compile_options(gemv_bench PRIVATE -O3 -mavx2 -mfma)

target_link_libraries(syrk_bench PUBLIC ${LIBS})
target_include_directories(syrk_bench PUBLIC ${PROJECT_SOURCE_DIR}/contrib/lde-matmul/syrk ${INCLUDES})
target_compile_options(syrk_bench PRIVATE -O3 -mavx2 -mfma)

# See the comment in eigen_avx512.cpp for why this is a library of its own.
add_library(gemm_eigen_avx512 SHARED eigen_avx512.cpp)
target_link_libraries(gemm_eigen_avx512 PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX)
target_compile_options(gemm_eigen_avx512 PRIVATE -O3 -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl)
set_target_properties(gemm_eigen_avx512 PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

target_link_libraries(gemm_bench PUBLIC ${LIBS} gemm_tuned gemm_eigen_avx512 ${CMAKE_DL_LIBS})
target_include_directories(gemm_bench PUBLIC ${PROJECT_SOURCE_DIR}/contrib/lde-matmul/gemm/baseline
                                             ${PROJECT_SOURCE_DIR}/contrib/lde-matmul ${INCLUDES})
target_compile_options(gemm_bench PRIVATE -O3 -mavx2 -mfma)
