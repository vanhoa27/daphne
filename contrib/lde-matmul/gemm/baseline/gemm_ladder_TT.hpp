#pragma once

#include <algorithm>
#include <omp.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "gemm_common.hpp"

template <typename VT>
inline void gemm_naive_TT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(N, K), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    auto *valuesLhs = lhs->getValues();
    auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            for (size_t k = 0; k < K; ++k) {
                acc += valuesLhs[k * lda + m] * valuesRhs[n * ldb + k];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

template <typename VT>
inline void gemm_naive_simd_TT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(N, K), res(M, N)
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
#pragma omp simd reduction(+ : acc)
            for (size_t k = 0; k < K; ++k) {
                acc += valuesLhs[k * lda + m] * valuesRhs[n * ldb + k];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

template <typename VT>
inline void gemm_unrolled_TT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(N, K), res(M, N)
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    const size_t K_vec = (K / 4) * 4;

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            size_t k;
            for (k = 0; k < K_vec; k += 4) {
                acc += valuesLhs[k * lda + m] * valuesRhs[n * ldb + k];
                acc += valuesLhs[(k + 1) * lda + m] * valuesRhs[n * ldb + (k + 1)];
                acc += valuesLhs[(k + 2) * lda + m] * valuesRhs[n * ldb + (k + 2)];
                acc += valuesLhs[(k + 3) * lda + m] * valuesRhs[n * ldb + (k + 3)];
            }

            // Tail
            for (; k < K; ++k) {
                acc += valuesLhs[k * lda + m] * valuesRhs[n * ldb + k];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

template <typename VT>
inline void gemm_reordered_TT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(N, K), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    auto *valuesLhs = lhs->getValues();
    auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    memset(valuesRes, VT(0), sizeof(VT) * M * N);
    for (size_t k{0}; k < K; ++k) {
        for (size_t m{0}; m < M; ++m) {
            const VT lhsElement = valuesLhs[k * lda + m];
#pragma omp simd
            for (size_t n = 0; n < N; ++n) {
                valuesRes[m * ldc + n] += lhsElement * valuesRhs[n * ldb + k];
            }
        }
    }
}

template <typename VT>
inline void gemm_ktiled_TT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(N, K), res(M, N)
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();
    constexpr size_t tileSize = 256;
    gemm_zero_result(valuesRes, M, N, ldc);

    for (size_t innerTile = 0; innerTile < K; innerTile += tileSize) {
        for (size_t m = 0; m < M; m++) {
            size_t innerTileEnd = std::min(K, innerTile + tileSize);
            for (size_t k = innerTile; k < innerTileEnd; k++) {
                const VT lhsElement = valuesLhs[k * lda + m];
                for (size_t n = 0; n < N; n++) {
                    valuesRes[m * ldc + n] += lhsElement * valuesRhs[n * ldb + k];
                }
            }
        }
    }
}

template <typename VT>
inline void gemm_tiled_omp_TT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(N, K), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    const int n_threads = omp_get_max_threads();

    constexpr size_t nc = 256;
    constexpr size_t mc = 256;
    // constexpr size_t kc = 128;

#pragma omp parallel for collapse(2) num_threads(n_threads)
    for (size_t mTile = 0; mTile < M; mTile += mc) {
        for (size_t nTile = 0; nTile < N; nTile += nc) {
            size_t mTileEnd = std::min(M, mTile + mc);
            size_t nTileEnd = std::min(N, nTile + nc);

            for (size_t m = mTile; m < mTileEnd; ++m) {
                for (size_t n = nTile; n < nTileEnd; ++n) {
                    VT acc{0};
#pragma omp simd reduction(+ : acc)
                    for (size_t k = 0; k < K; ++k) {
                        acc += valuesLhs[k * lda + m] * valuesRhs[n * ldb + k];
                    }
                    valuesRes[m * ldc + n] = acc;
                }
            }
        }
    }
}
