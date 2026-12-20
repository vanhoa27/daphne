#pragma once

#include <cstddef>
#include <immintrin.h>
#include <algorithm>
#include <omp.h>
#include <runtime/local/datastructures/DenseMatrix.h>

// Scalar reference for the NT layout; naive_simd_NT is the vectorised rung.
template <class VT>
inline void gemm_naive_NT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(M, K), rhs(N, K), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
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
                acc += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

template <class VT>
inline void gemm_naive_simd_NT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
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
#pragma omp simd reduction(+ : acc)
            for (size_t k = 0; k < K; ++k) {
                acc += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

// template type specializations for SIMD
// avx2 -> 256 bits, int32_t * 8 = 256 bits
// TODO: look at c++20 feature
// - [requires](https://en.cppreference.com/w/cpp/language/requires.html)
// - [constraints and concepts](https://en.cppreference.com/w/cpp/language/constraints.html)
// instead of using full specializations
template <>
inline void gemm_naive_simd_NT(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *lhs,
                                const DenseMatrix<int32_t> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    const size_t K_vec = (K / 8) * 8; // num of elements processed by simd

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            __m256i accV = _mm256_setzero_si256();

            size_t k;
            for (k = 0; k < K_vec; k += 8) {
                const __m256i lhsV = _mm256_loadu_si256((const __m256i *)&valuesLhs[m * lda + k]);
                const __m256i rhsV = _mm256_loadu_si256((const __m256i *)&valuesRhs[n * ldb + k]);
                const __m256i prodV = _mm256_mullo_epi32(lhsV, rhsV);
                accV = _mm256_add_epi32(accV, prodV);
            }

            // add up to sum
            int32_t res = 0;
            for (size_t i{0}; i < 8; ++i) {
                res += _mm256_extract_epi32(accV, i);
            }

            // //
            // https://stackoverflow.com/questions/6996764/fastest-way-to-do-horizontal-sse-vector-sum-or-other-reduction
            // int32_t res = 0;
            //
            // __mi128i

            // Tail
            for (; k < K; ++k) {
                res += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
            }

            valuesRes[m * ldc + n] = res;
        }
    }
}

template <>
inline void gemm_naive_simd_NT(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *lhs,
                                const DenseMatrix<uint32_t> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    const size_t K_vec = (K / 8) * 8; // num of elements processed by simd

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            __m256i accV = _mm256_setzero_si256();

            size_t k;
            for (k = 0; k < K_vec; k += 8) {
                const __m256i lhsV = _mm256_loadu_si256((const __m256i *)&valuesLhs[m * lda + k]);
                const __m256i rhsV = _mm256_loadu_si256((const __m256i *)&valuesRhs[n * ldb + k]);
                const __m256i prodV = _mm256_mullo_epi32(lhsV, rhsV);
                accV = _mm256_add_epi32(accV, prodV);
            }

            // add up to sum
            uint32_t res = 0;
            for (size_t i{0}; i < 8; ++i) {
                res += _mm256_extract_epi32(accV, i);
            }

            // Tail
            for (; k < K; ++k) {
                res += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
            }

            valuesRes[m * ldc + n] = res;
        }
    }
}

template <>
inline void gemm_naive_simd_NT(DenseMatrix<float> *&res, const DenseMatrix<float> *lhs,
                                const DenseMatrix<float> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    const size_t K_vec = (K / 8) * 8; // num of elements processed by simd

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            __m256 accV = _mm256_setzero_ps();

            size_t k;
            for (k = 0; k < K_vec; k += 8) {
                const __m256 lhsV = _mm256_loadu_ps(&valuesLhs[m * lda + k]);
                const __m256 rhsV = _mm256_loadu_ps(&valuesRhs[n * ldb + k]);

                // fmadd is actually slower for my benchmarks ...
                // #if defined(__FMA__)
                // accV = _mm256_fmadd_ps(lhsV, rhsV, accV);
                // #else

                __m256 prodV = _mm256_mul_ps(lhsV, rhsV);
                accV = _mm256_add_ps(accV, prodV);
                // #endif
            }

            // reduce to sum scalar
            // (cf. https://stackoverflow.com/questions/49941645/get-sum-of-values-stored-in-m256d-with-sse-avx)
            __m128 low = _mm256_castps256_ps128(accV);
            __m128 high = _mm256_extractf128_ps(accV, 1);
            __m128 sum = _mm_add_ps(low, high);
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            float res = _mm_cvtss_f32(sum);

            // Tail
            for (; k < K; ++k) {
                res += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
            }

            valuesRes[m * ldc + n] = res;
        }
    }
}

template <typename VT>
inline void gemm_unrolled_NT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(M, K), rhs(N, K), res(M, N)
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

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
                acc += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
                acc += valuesLhs[m * lda + (k + 1)] * valuesRhs[n * ldb + (k + 1)];
                acc += valuesLhs[m * lda + (k + 2)] * valuesRhs[n * ldb + (k + 2)];
                acc += valuesLhs[m * lda + (k + 3)] * valuesRhs[n * ldb + (k + 3)];
            }

            // Tail
            for (; k < K; ++k) {
                acc += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
            }
            valuesRes[m * ldc + n] = acc;
        }
    }
}

// MKN order as in NN. For NT it makes the inner rhs reads strided, where
// naive's MNK order reads both operands contiguously: the ablation should
// show that.
template <typename VT>
inline void gemm_reordered_NT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(M, K), rhs(N, K), res(M, N)
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();
    gemm_zero_result(valuesRes, M, N, ldc);

    for (size_t m{0}; m < M; ++m) {
        for (size_t k{0}; k < K; ++k) {
            const VT lhsElement = valuesLhs[m * lda + k];
            for (size_t n{0}; n < N; ++n) {
                valuesRes[m * ldc + n] += lhsElement * valuesRhs[n * ldb + k];
            }
        }
    }
}

template <typename VT>
inline void gemm_ktiled_NT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(M, K), rhs(N, K), res(M, N)
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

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
                const VT lhsElement = valuesLhs[m * lda + k];
                for (size_t n = 0; n < N; n++) {
                    valuesRes[m * ldc + n] += lhsElement * valuesRhs[n * ldb + k];
                }
            }
        }
    }
}

template <class VT>
inline void gemm_tiled_omp_NT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

    const size_t lda = lhs->getRowSkip();
    const size_t ldb = rhs->getRowSkip();
    const size_t ldc = res->getRowSkip();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    const int n_threads = omp_get_max_threads();

    constexpr size_t nc = 256;
    constexpr size_t mc = 256;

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
                        acc += valuesLhs[m * lda + k] * valuesRhs[n * ldb + k];
                    }
                    valuesRes[m * ldc + n] = acc;
                }
            }
        }
    }
}
