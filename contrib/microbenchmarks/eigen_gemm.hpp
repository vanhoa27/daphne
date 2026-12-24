#pragma once

#include <Eigen/Dense>
#include <cstddef>

// op(A) is M x K, op(B) is K x N, all matrices row-major.
template <typename VT>
void eigenGemm(size_t M, size_t N, size_t K, VT *a, size_t lda, bool transA, VT *b, size_t ldb, bool transB, VT *c,
               size_t ldc) {
    using RowMajor = Eigen::Matrix<VT, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using Map = Eigen::Map<RowMajor, Eigen::Unaligned, Eigen::OuterStride<>>;
    Map A(a, transA ? K : M, transA ? M : K, Eigen::OuterStride<>(lda));
    Map B(b, transB ? N : K, transB ? K : N, Eigen::OuterStride<>(ldb));
    Map C(c, M, N, Eigen::OuterStride<>(ldc));
    if (transA)
        transB ? void(C.noalias() = A.transpose() * B.transpose()) : void(C.noalias() = A.transpose() * B);
    else
        transB ? void(C.noalias() = A * B.transpose()) : void(C.noalias() = A * B);
}
