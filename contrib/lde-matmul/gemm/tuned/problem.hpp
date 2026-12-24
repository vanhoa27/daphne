#pragma once

#include <cstddef>

namespace gemm_tuned {

// C = op(A) * op(B) on raw row-major storage. op(A) is M x K, op(B) is K x N.
// A row skip counts elements and may exceed the width of the matrix.
template <typename T> struct Problem {
    size_t M, N, K;
    const T *A;
    size_t lda;
    bool transA;
    const T *B;
    size_t ldb;
    bool transB;
    T *C;
    size_t ldc;
    size_t threads = 1; // that share the L3 and memory bandwidth

    const T *a(size_t i, size_t p) const { return transA ? A + p * lda + i : A + i * lda + p; }
    const T *b(size_t p, size_t j) const { return transB ? B + j * ldb + p : B + p * ldb + j; }
    T *c(size_t i, size_t j) const { return C + i * ldc + j; }
};

} // namespace gemm_tuned
