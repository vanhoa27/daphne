cmake_minimum_required(VERSION 3.25.2)

project(matmulKernel)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_OPTIMIZE_DEPENDENCIES 1)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

add_library(gemm SHARED gemm/baseline/gemm.cpp gemm/baseline/gemm.hpp)
add_library(gemv SHARED gemv/gemv.cpp gemv/gemv.hpp)
add_library(syrk SHARED syrk/syrk.cpp syrk/syrk.hpp)

find_package(OpenMP REQUIRED)
list(APPEND LIBS OpenMP::OpenMP_CXX)

# add shared stuff
list(APPEND INCLUDES ${PROJECT_SOURCE_DIR}/shared)


if(NOT DEFINED DAPHNE)
    list(APPEND LIBS DataStructures IO MLIRParser LLVMSupport Util MLIRDaphneInference)

    if(USE_PAPI)
        find_library(PAPI_LIB NAMES libpapi.so HINTS ${PROJECT_BINARY_DIR}/installed/lib REQUIRED)
        list(APPEND LIBS ${PAPI_LIB})
    endif()

    # blas level 2
    target_link_libraries(gemv PUBLIC ${LIBS})
    target_include_directories(gemv PUBLIC ${INCLUDES})

    # blas level 3
    target_link_libraries(gemm PUBLIC ${LIBS})
    target_include_directories(gemm PUBLIC ${INCLUDES})
    target_link_libraries(syrk PUBLIC ${LIBS})
    target_include_directories(syrk PUBLIC ${INCLUDES})
else()
    # if daphne is defined -> standalone dev
    list(APPEND LIBS ${DAPHNE}/src/ /usr/local/include/ ${INCLUDES})

    # blas level 2
    target_include_directories(gemv PUBLIC ${LIBS})

    # blas level 3
    target_include_directories(gemm PUBLIC ${LIBS})
    target_include_directories(syrk PUBLIC ${LIBS})
endif()


target_compile_options(gemm PRIVATE -O3 -mavx2 -mfma)
target_compile_options(gemv PRIVATE -O3 -mavx2 -mfma)
target_compile_options(syrk PRIVATE -O3 -mavx2 -mfma)
