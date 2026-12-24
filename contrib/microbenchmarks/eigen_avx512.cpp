// Eigen's integer GEMM compiled for AVX-512. Eigen picks its instruction set at
// compile time, and its templates have the same symbol names whatever that is.
// In one binary the linker would keep a single copy for both builds, so this
// one lives in its own library with everything else hidden.

#include "eigen_gemm.hpp"

#include <cstdint>

#define DEFINE_EIGEN_AVX512(VT)                                                                                        \
    extern "C" __attribute__((visibility("default"))) void eigen_avx512_gemm_##VT(                                     \
        size_t M, size_t N, size_t K, VT *a, size_t lda, bool transA, VT *b, size_t ldb, bool transB, VT *c,           \
        size_t ldc) {                                                                                                  \
        eigenGemm<VT>(M, N, K, a, lda, transA, b, ldb, transB, c, ldc);                                                \
    }

DEFINE_EIGEN_AVX512(int8_t)
DEFINE_EIGEN_AVX512(int32_t)
DEFINE_EIGEN_AVX512(int64_t)
DEFINE_EIGEN_AVX512(uint8_t)
DEFINE_EIGEN_AVX512(uint32_t)
DEFINE_EIGEN_AVX512(uint64_t)
