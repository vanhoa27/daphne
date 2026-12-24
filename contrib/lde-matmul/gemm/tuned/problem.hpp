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
    // Whether the other side is cheaper, although C has to be transposed at the
    // end. Counts how many elements move, weighted by how much that costs: A is
    // read in place, or transposed into L3 and read again; B is packed into L2, or
    // transposed on the way. The weights are measured, but rough.
    bool cheaperTransposed() const {
        const double inA = double(M) * K, inB = double(N) * K, inC = double(M) * N;
        const double here = inA * (transA ? 1.8 : 0.3) + inB * (transB ? 1.6 : 1);
        const double there = inB * (transB ? 0.3 : 1.8) + inA * (transA ? 1 : 1.6) + 1.5 * inC;
        return there < here;
    }
};

} // namespace gemm_tuned
