#pragma once

#include "gemm_blis_macro_kernel.hpp"
#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "helper.hpp"

// this case has by far the worst cache locality
// Access to lhs, rhs is bad, perhaps look for different loop order
template <typename VT>
inline void gemm_optimized_TN_1(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumRows();

    auto *valuesLhs = lhs->getValues();
    auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            for (size_t k{0}; k < K; ++k) {
                acc += valuesLhs[k * M + m] * valuesRhs[k * N + n];
            }
            valuesRes[m * N + n] = acc;
        }
    }
}

template <typename VT>
inline void gemm_optimized_TN_2(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumRows();

    auto *valuesLhs = lhs->getValues();
    auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    memset(valuesRes, VT(0), sizeof(VT) * M * N);

    for (size_t m{0}; m < M; ++m) {
        for (size_t k{0}; k < K; ++k) {
            const VT lhs = valuesLhs[k * M + m];
            for (size_t n{0}; n < N; ++n) {
                valuesRes[m * N + n] += lhs * valuesRhs[k * N + n];
            }
        }
    }
}

template <typename VT>
inline void gemm_optimized_TN_3(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumRows();

    auto *valuesLhs = lhs->getValues();
    auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    constexpr size_t kc = 128;
    constexpr size_t nc = 256;
    constexpr size_t mc = 256;

    memset(valuesRes, VT(0), sizeof(VT) * M * N);

    const int n_threads = omp_get_max_threads();

#pragma omp parallel for shared(valuesRes, valuesLhs, valuesRhs, M, N, K) default(none) collapse(2)                    \
    num_threads(n_threads)
    for (size_t mTile = 0; mTile < M; mTile += mc) {
        for (size_t nTile = 0; nTile < N; nTile += nc) {
            size_t mTileEnd = std::min(M, mTile + mc);
            size_t nTileEnd = std::min(N, nTile + nc);

            for (size_t kTile{0}; kTile < K; kTile += kc) {
                size_t kTileEnd = std::min(K, kTile + kc);

                for (size_t m = mTile; m < mTileEnd; ++m) {
                    for (size_t k = kTile; k < kTileEnd; ++k) {
                        const VT lhsElement = valuesLhs[k * M + m];

                        for (size_t n = nTile; n < nTileEnd; ++n) {
                            valuesRes[m * N + n] += lhsElement * valuesRhs[k * N + n];
                        }
                    }
                }
            }
        }
    }
}

template <typename VT>
inline void gemm_optimized_TN_4(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    genericMatMulKernelMBlockParallel<VT, true, false>(M, N, K, valuesRes, valuesLhs, valuesRhs, lda, ldb, ldc);
}

template <typename VT>
inline void gemm_optimized_TN_5(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumRows();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    genericMatMulKernelMacroParallel<VT, true, false>(M, N, K, valuesRes, valuesLhs, valuesRhs, lda, ldb, ldc);
}
