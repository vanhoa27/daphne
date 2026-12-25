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

    // Bytes of all operands of an m x n part of C.
    size_t bytes(size_t m, size_t n) const { return (m * K + K * n + m * n) * sizeof(T); }

    // The same product seen from the other side: C^T = op(B)^T * op(A)^T.
    Problem transposed(T *resultT, size_t skip) const {
        return {N, M, K, B, ldb, !transB, A, lda, !transA, resultT, skip, threads};
    }
    // Whether the other side is cheaper for an m x n part of C, although that has to
    // be transposed at the end. Compares how many elements are moved in either way, relative to packing
    // B: reading A in place is free, transposing it costs a little more. Fitted to
    // timing both for all types and transposes on 18 shapes.
    bool cheaperTransposed(size_t m, size_t n) const {
        const double inA = double(m) * K, inB = double(n) * K, inC = double(m) * n;
        const double here = (transA ? 1.2 * inA : 0) + (transB ? 0.8 : 1) * inB;
        const double there = (transB ? 0 : 1.2 * inB) + (transA ? 1 : 0.8) * inA + inC;
        return there < here;
    }
};

} // namespace gemm_tuned
