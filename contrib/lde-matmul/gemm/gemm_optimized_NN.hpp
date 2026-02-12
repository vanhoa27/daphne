#pragma once

#include <cstddef>
#include <immintrin.h>
#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "gemm_blis_macro_kernel.hpp"
#include "helper.hpp"

// Naive approach using 1 acc register
template <class VT>
inline void gemm_optimized_NN_1(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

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
                acc += valuesLhs[m * lda + k] * valuesRhs[k * ldb + n];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

// manual loop unrolling
// NOTE: acutally seems to be slower
template <class VT>
inline void gemm_optimized_NN_2(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    auto *valuesRes = res->getValues();

    const size_t K_vec = (K / 4) * 4;

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            size_t k;
            for (k = 0; k < K_vec; k += 4) {
                acc += valuesLhs[m * lda + k] * valuesRhs[k * ldb + n];
                acc += valuesLhs[m * lda + k + 1] * valuesRhs[(k + 1) * ldb + n];
                acc += valuesLhs[m * lda + k + 2] * valuesRhs[(k + 2) * ldb + n];
                acc += valuesLhs[m * lda + k + 3] * valuesRhs[(k + 3) * ldb + n];
            }

            // Tail
            for (; k < K; ++k) {
                acc += valuesLhs[m * lda + k] * valuesRhs[k * ldb + n];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

// Loop ordering MKN for better cache-efficiency
template <class VT>
inline void gemm_optimized_NN_3(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(M, K), rhs(K, N), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();
    memset(valuesRes, VT(0), sizeof(VT) * M * N);

    for (size_t m{0}; m < M; ++m) {
        for (size_t k{0}; k < K; ++k) {
            const VT lhsElement = valuesLhs[m * lda + k];
            for (size_t n{0}; n < N; ++n) {
                valuesRes[m * ldc + n] += lhsElement * valuesRhs[k * ldb + n];
            }
        }
    }
}

// tiling w.o. MIMD
template <class VT>
inline void gemm_optimized_NN_4(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    constexpr size_t tileSize = 256;

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();
    memset(valuesRes, 0, sizeof(VT) * M * N);

    for (size_t innerTile = 0; innerTile < K; innerTile += tileSize) {
        for (size_t m = 0; m < M; m++) {
            size_t innerTileEnd = std::min(K, innerTile + tileSize);
            for (size_t k = innerTile; k < innerTileEnd; k++) {
                const VT lhsElement = valuesLhs[m * lda + k];
                for (size_t n = 0; n < N; n++) {
                    valuesRes[m * ldc + n] += lhsElement * valuesRhs[k * ldb + n];
                }
            }
        }
    }
}

// tiling with MIMD
template <class VT>
inline void gemm_optimized_NN_5(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    // https://www.cs.utexas.edu/~flame/pubs/TOMS-BLIS-Analytical.pdf
    // TODO: query this at compile or runtime
    // constexpr size_t L1CacheSize = 192 * 1024;
    // constexpr size_t L2CacheSize = 3 * 1024 * 1024;
    // constexpr size_t L3CacheSize = 16 * 1024 * 1024;
    //
    // constexpr double gamma = 0.2;
    //
    // constexpr size_t mr = 4;
    // constexpr size_t nr = 4;
    //
    // constexpr size_t kc = static_cast<size_t>((L1CacheSize * gamma) / ((mr + nr) * sizeof(VT)));
    // constexpr size_t nc = static_cast<size_t>((L2CacheSize * gamma) / (kc * sizeof(VT)));
    // constexpr size_t mc = static_cast<size_t>((L3CacheSize * gamma) / (kc * sizeof(VT)));

    constexpr size_t kc = 256;
    constexpr size_t nc = 256;
    constexpr size_t mc = 128;

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();
    memset(valuesRes, 0, sizeof(VT) * M * N);

    const int n_threads = omp_get_max_threads();

#pragma omp parallel for collapse(2) num_threads(n_threads)
    for (size_t mTile = 0; mTile < M; mTile += mc) {
        for (size_t nTile = 0; nTile < N; nTile += nc) {
            size_t mTileEnd = std::min(M, mTile + mc);
            size_t nTileEnd = std::min(N, nTile + nc);

            for (size_t kTile = 0; kTile < K; kTile += kc) {
                size_t kTileEnd = std::min(K, kTile + kc);

                for (size_t m = mTile; m < mTileEnd; m++) {
                    for (size_t k = kTile; k < kTileEnd; k++) {
                        VT lhsElement = valuesLhs[m * lda + k];

                        for (size_t n = nTile; n < nTileEnd; n++) {
                            valuesRes[m * ldc + n] += lhsElement * valuesRhs[k * ldb + n];
                        }
                    }
                }
            }
        }
    }
}

// idea based on micro-kernels, https://arxiv.org/pdf/1609.00076v1

// if one knows how to optimize the case C := AB + C, it is ez to extend to all lvl-3 BLAS functionality
// for good performance we definitely need a well optimized (probably mutliple) micro-kernels
template <>
inline void gemm_optimized_NN_5(DenseMatrix<float> *&res, const DenseMatrix<float> *lhs,
                                const DenseMatrix<float> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    alignas(64) static float blockA_packed[MC * KC];
    alignas(64) static float blockB_packed[NC * KC];

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    for (size_t j = 0; j < N; j += NC) {
        const size_t nc = std::min(NC, N - j);

        for (size_t p = 0; p < K; p += KC) {
            const size_t kc = std::min(KC, K - p);
            // packBlockB(&valuesRhs[p * ldb + j], blockB_packed, nc, kc, ldb);
            packBlockRhs<float, false, NR>(&valuesRhs[p * ldb + j], blockB_packed, nc, kc, ldb);

            for (size_t i = 0; i < M; i += MC) {
                const size_t mc = std::min(MC, M - i);
                // packBlockA(&valuesLhs[i * lda + p], blockA_packed, mc, kc, ldb);
                packBlockLhs<float, false, MR>(&valuesLhs[i * lda + p], blockA_packed, mc, kc, ldb);
                macroKernelGEMM<float, MR, NR>(valuesRes, blockA_packed, blockB_packed, mc, nc, kc, ldc, i, j);
            }
        }
    }
}

template <>
inline void gemm_optimized_NN_5(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *lhs,
                                const DenseMatrix<int32_t> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    genericMatMulKernel<int32_t, MC, NC, KC, MR, NR, false, false>(M, N, K, valuesRes, valuesLhs, valuesRhs, lda, ldb,
                                                                   ldc);
}
