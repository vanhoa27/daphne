#pragma once

#include <algorithm>
#include <array>
#include <immintrin.h>
#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

template <typename VT> struct GemmTraits {
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 4;
    static constexpr size_t MC = MR * 40;
    static constexpr size_t NC = NR * 200;
    static constexpr size_t KC = 512;
};

template <> struct GemmTraits<float> {
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 4;
    static constexpr size_t MC = MR * 40;
    static constexpr size_t NC = NR * 200;
    static constexpr size_t KC = 512;
};

template <class VT, bool TransA, size_t MR>
inline void packPanelLhs(const VT *lhs, VT *lhsBlockPacked, const size_t mr, const size_t kc, const size_t lda) {
    for (size_t p = 0; p < kc; ++p) {
        for (size_t i = 0; i < mr; ++i) {
            if constexpr (TransA) {
                *lhsBlockPacked++ = lhs[p * lda + i];
            } else {
                *lhsBlockPacked++ = lhs[i * lda + p];
            }
        }
        for (size_t j = mr; j < MR; ++j) {
            *lhsBlockPacked++ = 0;
        }
    }
}

// by default we always assume the data is in row major, except for if trans is true
template <class VT, bool TransA, size_t MR>
inline void packBlockLhs(const VT *lhs, VT *blockA_packed, const size_t mc, const size_t kc, const size_t lda) {
#pragma omp parallel for
    for (size_t i = 0; i < mc; i += MR) {
        const size_t mr = std::min(MR, mc - i);
        if constexpr (TransA) {
            packPanelLhs<VT, TransA, MR>(&lhs[i], &blockA_packed[i * kc], mr, kc, lda);
        } else {
            packPanelLhs<VT, TransA, MR>(&lhs[i * lda], &blockA_packed[i * kc], mr, kc, lda);
        }
    }
}

template <class VT, bool TransB, size_t NR>
inline void packPanelRhs(const VT *rhs, VT *rhsBlockPacked, const size_t nr, const size_t kc, const size_t ldb) {
    for (size_t p = 0; p < kc; p++) {
        for (size_t j = 0; j < nr; j++) {
            if constexpr (TransB) {
                *rhsBlockPacked++ = rhs[j * ldb + p];
            } else {
                *rhsBlockPacked++ = rhs[p * ldb + j];
            }
        }
        for (size_t j = nr; j < NR; j++) {
            *rhsBlockPacked++ = 0;
        }
    }
}

template <class VT, bool TransB, size_t NR>
inline void packBlockRhs(const VT *rhs, VT *rhsBlockPacked, const size_t nc, const size_t kc, const size_t ldb) {
#pragma omp parallel for
    for (size_t j = 0; j < nc; j += NR) {
        size_t nr = std::min(NR, nc - j);

        if constexpr (TransB) {
            packPanelRhs<VT, TransB, NR>(&rhs[j * ldb], &rhsBlockPacked[j * kc], nr, kc, ldb);
        } else {
            packPanelRhs<VT, TransB, NR>(&rhs[j], &rhsBlockPacked[j * kc], nr, kc, ldb);
        }
    }
}

template <class VT, size_t MR, size_t NR>
inline void zeroMicroBlock(VT *ResMR_NR, const size_t mr, const size_t nr, const size_t ldc) {
#pragma GCC unroll(MR)
    for (size_t i = 0; i < mr; ++i) {
#pragma GCC unroll(NR)
        for (size_t j = 0; j < nr; ++j) {
            ResMR_NR[i * ldc + j] = 0;
        }
    }
}

template <class VT, size_t MR, size_t NR>
void microKernel(VT *ResMR_NR, const VT *LhsBlockPacked, const VT *RhsBlockPacked, const size_t mr, const size_t nr,
                 const size_t kc, const size_t ldc) {
    // https://stackoverflow.com/questions/4905213/variable-number-of-variables-in-c
    // TODO: look at compiled asm if the compiler really uses separate registers

    std::array<VT, MR * NR> accRegs;
    std::array<VT, MR> lhsRegs;

#pragma GCC unroll(MR)
    for (size_t i = 0; i < MR; ++i) {
#pragma GCC unroll(NR)
        for (size_t j = 0; j < NR; ++j) {
            accRegs[i * NR + j] = 0;
        }
    }

    // accumulate dot products in registers
    for (size_t p = 0; p < kc; ++p) {
#pragma GCC unroll(MR)
        for (size_t i = 0; i < MR; ++i) {
            lhsRegs[i] = LhsBlockPacked[p * MR + i];
        }

#pragma GCC unroll(NR)
        for (size_t j = 0; j < NR; ++j) {

#pragma GCC unroll(MR)
            for (size_t i = 0; i < MR; ++i) {
                accRegs[i * NR + j] += lhsRegs[i] * RhsBlockPacked[p * NR + j];
            }
        }
    }

// store the acc
#pragma GCC unroll(MR)
    for (size_t i = 0; i < mr; ++i) {
#pragma GCC unroll(NR)
        for (size_t j = 0; j < nr; ++j) {
            ResMR_NR[i * ldc + j] += accRegs[i * NR + j];
        }
    }
}

// template <>
// inline void microKernel<double, 4, 4>(double *ResMR_NR, const double *LhsBlockPacked, const double *RhsBlockPacked,
//                                       const size_t mr, const size_t nr, const size_t kc, const size_t ldc) {
//
//     // we have 16 regs
//     __m256d a0_acc = _mm256_setzero_pd();
//     __m256d a1_acc = _mm256_setzero_pd();
//     __m256d a2_acc = _mm256_setzero_pd();
//     __m256d a3_acc = _mm256_setzero_pd();
//
//
//     for (size_t p = 0; p < kc; ++p) {
//         const __m256d b = _mm256_loadu_pd(&RhsBlockPacked[p * 4]);
//
//         const __m256d a0p_reg = _mm256_set1_pd(LhsBlockPacked[p * 4]);
//         a0_acc = _mm256_fmadd_pd(a0p_reg, b, a0_acc);
//
//         const __m256d a1p_reg = _mm256_set1_pd(LhsBlockPacked[p * 4 + 1]);
//         a1_acc = _mm256_fmadd_pd(a1p_reg, b, a1_acc);
//
//         const __m256d a2p_reg = _mm256_set1_pd(LhsBlockPacked[p * 4 + 2]);
//         a2_acc = _mm256_fmadd_pd(a2p_reg, b, a2_acc);
//
//         const __m256d a3p_reg = _mm256_set1_pd(LhsBlockPacked[p * 4 + 3]);
//         a3_acc = _mm256_fmadd_pd(a3p_reg, b, a3_acc);
//     }
//
//     // Load existing values and add (accumulate) the new results
//     __m256d res0 = _mm256_loadu_pd(&ResMR_NR[0 * ldc]);
//     _mm256_storeu_pd(&ResMR_NR[0 * ldc], _mm256_add_pd(res0, a0_acc));
//
//     __m256d res1 = _mm256_loadu_pd(&ResMR_NR[1 * ldc]);
//     _mm256_storeu_pd(&ResMR_NR[1 * ldc], _mm256_add_pd(res1, a1_acc));
//
//     __m256d res2 = _mm256_loadu_pd(&ResMR_NR[2 * ldc]);
//     _mm256_storeu_pd(&ResMR_NR[2 * ldc], _mm256_add_pd(res2, a2_acc));
//
//     __m256d res3 = _mm256_loadu_pd(&ResMR_NR[3 * ldc]);
//     _mm256_storeu_pd(&ResMR_NR[3 * ldc], _mm256_add_pd(res3, a3_acc));
// }

template <class VT, size_t MR, size_t NR>
inline void macroKernelGEMM_ZeroInit(VT *resMR_NR, VT *lhsBlockPacked, VT *rhsBlockPacked, const size_t mc,
                                     const size_t nc, const size_t kc, const size_t ldc, size_t i, size_t j) {
#pragma omp parallel for
    for (size_t jr = 0; jr < nc; jr += NR) {
        const size_t nr = std::min(NR, nc - jr);
        for (size_t ir = 0; ir < mc; ir += MR) {
            const size_t mr = std::min(MR, mc - ir);
            zeroMicroBlock<VT, MR, NR>(&resMR_NR[(i + ir) * ldc + (j + jr)], mr, nr, ldc);
            microKernel<VT, MR, NR>(&resMR_NR[(i + ir) * ldc + (j + jr)], &lhsBlockPacked[ir * kc],
                                    &rhsBlockPacked[jr * kc], mr, nr, kc, ldc);
        }
    }
}

template <class VT, size_t MR, size_t NR>
inline void macroKernelGEMM(VT *resMR_NR, VT *lhsBlockPacked, VT *rhsBlockPacked, const size_t mc, const size_t nc,
                            const size_t kc, const size_t ldc, size_t i, size_t j) {

#pragma omp parallel for
    for (size_t jr = 0; jr < nc; jr += NR) {
        const size_t nr = std::min(NR, nc - jr);
        for (size_t ir = 0; ir < mc; ir += MR) {
            const size_t mr = std::min(MR, mc - ir);
            microKernel<VT, MR, NR>(&resMR_NR[(i + ir) * ldc + (j + jr)], &lhsBlockPacked[ir * kc],
                                    &rhsBlockPacked[jr * kc], mr, nr, kc, ldc);
        }
    }
}

template <class VT, bool TransA, bool TransB>
inline void genericMatMulKernel(const size_t M, const size_t N, const size_t K, VT *valuesRes, const VT *valuesLhs,
                                const VT *valuesRhs, const size_t lda, const size_t ldb, const size_t ldc) {

    using Traits = GemmTraits<VT>;

    constexpr size_t MC = Traits::MC;
    constexpr size_t NC = Traits::NC;
    constexpr size_t KC = Traits::KC;
    constexpr size_t MR = Traits::MR;
    constexpr size_t NR = Traits::NR;

    VT *lhsBlockPacked = static_cast<VT *>(std::aligned_alloc(64, MC * KC * sizeof(VT)));
    VT *rhsBlockPacked = static_cast<VT *>(std::aligned_alloc(64, NC * KC * sizeof(VT)));

    for (size_t j = 0; j < N; j += NC) {
        const size_t nc = std::min(NC, N - j);

        for (size_t p = 0; p < K; p += KC) {
            const size_t kc = std::min(KC, K - p);

            const VT *valsRhs;

            if constexpr (TransB) {
                valsRhs = &valuesRhs[j * ldb + p];
            } else {
                valsRhs = &valuesRhs[p * ldb + j];
            }
            packBlockRhs<VT, TransB, NR>(valsRhs, rhsBlockPacked, nc, kc, ldb);

            for (size_t i = 0; i < M; i += MC) {
                const size_t mc = std::min(MC, M - i);

                const VT *valsLhs;

                if constexpr (TransA) {
                    valsLhs = &valuesLhs[p * lda + i];
                } else {
                    valsLhs = &valuesLhs[i * lda + p];
                }
                packBlockLhs<VT, TransA, MR>(valsLhs, lhsBlockPacked, mc, kc, lda);

                if (p == 0) [[unlikely]] {
                    macroKernelGEMM_ZeroInit<VT, MR, NR>(valuesRes, lhsBlockPacked, rhsBlockPacked, mc, nc, kc, ldc, i,
                                                         j);
                } else [[likely]] {
                    macroKernelGEMM<VT, MR, NR>(valuesRes, lhsBlockPacked, rhsBlockPacked, mc, nc, kc, ldc, i, j);
                }
            }
        }
    }

    std::free(lhsBlockPacked);
    std::free(rhsBlockPacked);
}
