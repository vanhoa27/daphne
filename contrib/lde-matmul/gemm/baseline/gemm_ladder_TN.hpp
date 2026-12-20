#pragma once

#include <algorithm>
#include <omp.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "gemm_common.hpp"

// this case has by far the worst cache locality
// Access to lhs, rhs is bad, perhaps look for different loop order
template <typename VT>
inline void gemm_naive_TN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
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
            for (size_t k{0}; k < K; ++k) {
                acc += valuesLhs[k * lda + m] * valuesRhs[k * ldb + n];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

template <typename VT>
inline void gemm_naive_simd_TN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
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
                acc += valuesLhs[k * lda + m] * valuesRhs[k * ldb + n];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

template <typename VT>
inline void gemm_unrolled_TN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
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
                acc += valuesLhs[k * lda + m] * valuesRhs[k * ldb + n];
                acc += valuesLhs[(k + 1) * lda + m] * valuesRhs[(k + 1) * ldb + n];
                acc += valuesLhs[(k + 2) * lda + m] * valuesRhs[(k + 2) * ldb + n];
                acc += valuesLhs[(k + 3) * lda + m] * valuesRhs[(k + 3) * ldb + n];
            }

            // Tail
            for (; k < K; ++k) {
                acc += valuesLhs[k * lda + m] * valuesRhs[k * ldb + n];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

template <typename VT>
inline void gemm_reordered_TN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    gemm_zero_result(valuesRes, M, N, ldc);

    for (size_t m{0}; m < M; ++m) {
        for (size_t k{0}; k < K; ++k) {
            const VT lhsElement = valuesLhs[k * lda + m];
            for (size_t n{0}; n < N; ++n) {
                valuesRes[m * ldc + n] += lhsElement * valuesRhs[k * ldb + n];
            }
        }
    }
}

template <typename VT>
inline void gemm_ktiled_TN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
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
                    valuesRes[m * ldc + n] += lhsElement * valuesRhs[k * ldb + n];
                }
            }
        }
    }
}

template <typename VT>
inline void gemm_tiled_omp_TN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    constexpr size_t kc = 128;
    constexpr size_t nc = 256;
    constexpr size_t mc = 256;

    gemm_zero_result(valuesRes, M, N, ldc);

    const int n_threads = omp_get_max_threads();

#pragma omp parallel for shared(valuesRes, valuesLhs, valuesRhs, M, N, K, lda, ldb, ldc) default(none) collapse(2)     \
    num_threads(n_threads)
    for (size_t mTile = 0; mTile < M; mTile += mc) {
        for (size_t nTile = 0; nTile < N; nTile += nc) {
            size_t mTileEnd = std::min(M, mTile + mc);
            size_t nTileEnd = std::min(N, nTile + nc);

            for (size_t kTile{0}; kTile < K; kTile += kc) {
                size_t kTileEnd = std::min(K, kTile + kc);

                for (size_t m = mTile; m < mTileEnd; ++m) {
                    for (size_t k = kTile; k < kTileEnd; ++k) {
                        const VT lhsElement = valuesLhs[k * lda + m];

                        for (size_t n = nTile; n < nTileEnd; ++n) {
                            valuesRes[m * ldc + n] += lhsElement * valuesRhs[k * ldb + n];
                        }
                    }
                }
            }
        }
    }
}
