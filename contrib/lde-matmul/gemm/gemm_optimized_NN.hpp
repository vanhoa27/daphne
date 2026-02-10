#pragma once

#include <immintrin.h>
#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "helper.hpp"

// Naive approach using 1 acc register
template <class VT>
inline void gemm_optimized_NN_1(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            for (size_t k{0}; k < K; ++k) {
                acc += valuesLhs[m * K + k] * valuesRhs[k * N + n];
            }
            valuesRes[m * N + n] = acc;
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

    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            size_t max_rem_k = K - (K % 4);
            for (size_t k{0}; k < K; k += 4) {
                acc += valuesLhs[m * K + k] * valuesRhs[k * N + n];
                acc += valuesLhs[m * K + k + 1] * valuesRhs[(k + 1) * N + n];
                acc += valuesLhs[m * K + k + 2] * valuesRhs[(k + 2) * N + n];
                acc += valuesLhs[m * K + k + 3] * valuesRhs[(k + 3) * N + n];
            }

            // Tail
            for (size_t rem{max_rem_k}; rem < K; ++rem) {
                acc += valuesLhs[m * K + rem] * valuesRhs[rem * N + n];
            }
            valuesRes[m * N + n] = acc;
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

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();
    memset(valuesRes, VT(0), sizeof(VT) * M * N);

    for (size_t m{0}; m < M; ++m) {
        for (size_t k{0}; k < K; ++k) {
            for (size_t n{0}; n < N; ++n) {
                valuesRes[m * N + n] += valuesLhs[m * K + k] * valuesRhs[k * N + n];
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
    constexpr size_t tileSize = 256;

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();
    memset(valuesRes, 0, sizeof(VT) * M * N);

    for (size_t innerTile = 0; innerTile < K; innerTile += tileSize) {
        for (size_t m = 0; m < M; m++) {
            size_t innerTileEnd = std::min(K, innerTile + tileSize);
            for (size_t k = innerTile; k < innerTileEnd; k++) {
                for (size_t n = 0; n < N; n++) {
                    valuesRes[m * N + n] += valuesLhs[m * K + k] * valuesRhs[k * N + n];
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

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();
    memset(valuesRes, 0, sizeof(VT) * M * N);

    const int n_threads = omp_get_max_threads();

#pragma omp parallel for shared(valuesRes, valuesLhs, valuesRhs) default(none) firstprivate(M, N, K) collapse(2)       \
    num_threads(n_threads)
    for (size_t mTile = 0; mTile < M; mTile += mc) {
        for (size_t nTile = 0; nTile < N; nTile += nc) {
            size_t mTileEnd = std::min(M, mTile + mc);
            size_t nTileEnd = std::min(N, nTile + nc);

            for (size_t kTile = 0; kTile < K; kTile += kc) {
                size_t kTileEnd = std::min(K, kTile + kc);

                for (size_t m = mTile; m < mTileEnd; m++) {
                    for (size_t k = kTile; k < kTileEnd; k++) {
                        VT lhsElement = valuesLhs[m * K + k];

                        for (size_t n = nTile; n < nTileEnd; n++) {
                            valuesRes[m * N + n] += lhsElement * valuesRhs[k * N + n];
                        }
                    }
                }
            }
        }
    }
}

