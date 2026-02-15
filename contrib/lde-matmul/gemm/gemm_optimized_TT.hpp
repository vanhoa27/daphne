#pragma once

#include "gemm_blis_macro_kernel.hpp"
#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "helper.hpp"

template <typename VT>
inline void gemm_optimized_TT_1(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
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
inline void gemm_optimized_TT_2(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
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
inline void gemm_optimized_TT_3(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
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

template <typename VT>
inline void gemm_optimized_TT_4(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();
    genericMatMulKernelMBlockParallel<VT, true, true>(M, N, K, valuesRes, valuesLhs, valuesRhs, lda, ldb, ldc);
}

template <typename VT>
inline void gemm_optimized_TT_5(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();
    genericMatMulKernelMacroParallel<VT, true, true>(M, N, K, valuesRes, valuesLhs, valuesRhs, lda, ldb, ldc);
}
