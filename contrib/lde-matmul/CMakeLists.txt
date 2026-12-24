cmake_minimum_required(VERSION 3.25.2)

project(matmulKernel)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_OPTIMIZE_DEPENDENCIES 1)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

add_library(gemm SHARED gemm/baseline/gemm.cpp gemm/baseline/gemm.hpp)
add_library(gemm_tuned SHARED gemm/tuned/gemm.cpp gemm/tuned/gemm.hpp)
add_library(gemv SHARED gemv/gemv.cpp gemv/gemv.hpp)
add_library(syrk SHARED syrk/syrk.cpp syrk/syrk.hpp)

find_package(OpenMP REQUIRED)
list(APPEND LIBS OpenMP::OpenMP_CXX)

# add shared stuff
list(APPEND INCLUDES ${PROJECT_SOURCE_DIR}/shared)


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
# No shared/ on the include path: the tuned kernel carries its own packing and
# micro kernel so changing it cannot change the baseline it is measured against.
target_link_libraries(gemm_tuned PUBLIC ${LIBS})
target_link_libraries(syrk PUBLIC ${LIBS})
target_include_directories(syrk PUBLIC ${INCLUDES})


target_compile_options(gemm PRIVATE -O3 -mavx2 -mfma)
target_compile_options(gemm_tuned PRIVATE -O3 -mavx2 -mfma)
# The tuned kernel may bring its own flags, one per line, so that using another
# ISA extension needs no change outside gemm/tuned/. A plain list instead of an
# included CMake file: it can only affect the tuned target.
set(GEMM_TUNED_FLAGS_FILE ${CMAKE_CURRENT_SOURCE_DIR}/gemm/tuned/compile_flags.txt)
file(GLOB GEMM_TUNED_FLAGS_PRESENT CONFIGURE_DEPENDS ${GEMM_TUNED_FLAGS_FILE})
if(GEMM_TUNED_FLAGS_PRESENT)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GEMM_TUNED_FLAGS_FILE})
    file(STRINGS ${GEMM_TUNED_FLAGS_FILE} GEMM_TUNED_FLAGS)
    target_compile_options(gemm_tuned PRIVATE ${GEMM_TUNED_FLAGS})
endif()
target_compile_options(gemv PRIVATE -O3 -mavx2 -mfma)
target_compile_options(syrk PRIVATE -O3 -mavx2 -mfma)
