#pragma once

#include <array>
#include <cstddef>
#include <immintrin.h>

namespace gemm_tuned {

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

template <typename VT, size_t PackOffset, size_t... Is, typename... AccTypes>
void loadAccImpl(VT *res, const size_t ldc, std::index_sequence<Is...>, AccTypes &...resAccs) {
    using AccType = std::common_type_t<AccTypes...>;
    AccType *accPtrs[] = {&resAccs...};
    ((*accPtrs[Is] = _mm256_loadu_ps((&res[(Is / 2) * ldc + (Is % 2) * PackOffset]))), ...);
}

// for floats avx2 the pack offset is 8
template <typename VT, size_t PackOffset, typename... AccTypes>
void loadAcc(VT *res, const size_t ldc, AccTypes &...resAccs) {
    constexpr size_t NumAccs = sizeof...(AccTypes);
    loadAccImpl<VT, PackOffset>(res, ldc, std::make_index_sequence<NumAccs>{}, resAccs...);
}

alignas(64) static int8_t mask256[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};

static inline __m256i buildColMask256(size_t nr) { return _mm256_cvtepi8_epi32(_mm_loadu_si64(&mask256[8 - nr])); }

static inline void loadAcc(float *ResMR_NR, size_t ldc, __m256 &resAcc00, __m256 &resAcc01, __m256 &resAcc10,
                           __m256 &resAcc11) {
    resAcc00 = _mm256_loadu_ps(&ResMR_NR[0]);
    resAcc01 = _mm256_loadu_ps(&ResMR_NR[ldc]);
    resAcc10 = _mm256_loadu_ps(&ResMR_NR[2 * ldc]);
    resAcc11 = _mm256_loadu_ps(&ResMR_NR[3 * ldc]);
}

static inline void loadAccMasked(float *ResMR_NR, const size_t ldc, const size_t mr, const size_t nr, __m256 &resAcc00,
                                 __m256 &resAcc01, __m256 &resAcc10, __m256 &resAcc11) {
    __m256i colMask;
    bool needMask = (nr < 8);

    if (needMask) {
        colMask = buildColMask256(nr);
    }

    // Load row 0
    if (mr >= 1) {
        if (needMask) {
            resAcc00 = _mm256_maskload_ps(&ResMR_NR[0], colMask);
        } else {
            resAcc00 = _mm256_loadu_ps(&ResMR_NR[0]);
        }
    } else {
        resAcc00 = _mm256_setzero_ps();
    }

    // Load row 1
    if (mr >= 2) {
        if (needMask) {
            resAcc01 = _mm256_maskload_ps(&ResMR_NR[ldc], colMask);
        } else {
            resAcc01 = _mm256_loadu_ps(&ResMR_NR[ldc]);
        }
    } else {
        resAcc01 = _mm256_setzero_ps();
    }

    // Load row 2
    if (mr >= 3) {
        if (needMask) {
            resAcc10 = _mm256_maskload_ps(&ResMR_NR[2 * ldc], colMask);
        } else {
            resAcc10 = _mm256_loadu_ps(&ResMR_NR[2 * ldc]);
        }
    } else {
        resAcc10 = _mm256_setzero_ps();
    }

    // Load row 3
    if (mr >= 4) {
        if (needMask) {
            resAcc11 = _mm256_maskload_ps(&ResMR_NR[3 * ldc], colMask);
        } else {
            resAcc11 = _mm256_loadu_ps(&ResMR_NR[3 * ldc]);
        }
    } else {
        resAcc11 = _mm256_setzero_ps();
    }
}

static inline void storeAcc(float *ResMR_NR, size_t ldc, __m256 resAcc00, __m256 resAcc01, __m256 resAcc10,
                            __m256 resAcc11) {
    _mm256_storeu_ps(&ResMR_NR[0], resAcc00);
    _mm256_storeu_ps(&ResMR_NR[ldc], resAcc01);
    _mm256_storeu_ps(&ResMR_NR[2 * ldc], resAcc10);
    _mm256_storeu_ps(&ResMR_NR[3 * ldc], resAcc11);
}

static inline void storeAccMasked(float *ResMR_NR, const size_t ldc, const size_t mr, const size_t nr, __m256 resAcc00,
                                  __m256 resAcc01, __m256 resAcc10, __m256 resAcc11) {

    __m256i colMask = (nr < 8) ? buildColMask256(nr) : __m256i{};
    bool needMask = (nr < 8);

    if (mr >= 1) {
        if (needMask)
            _mm256_maskstore_ps(&ResMR_NR[0], colMask, resAcc00);
        else
            _mm256_storeu_ps(&ResMR_NR[0], resAcc00);
    }

    if (mr >= 2) {
        if (needMask)
            _mm256_maskstore_ps(&ResMR_NR[ldc], colMask, resAcc01);
        else
            _mm256_storeu_ps(&ResMR_NR[ldc], resAcc01);
    }

    if (mr >= 3) {
        if (needMask)
            _mm256_maskstore_ps(&ResMR_NR[2 * ldc], colMask, resAcc10);
        else
            _mm256_storeu_ps(&ResMR_NR[2 * ldc], resAcc10);
    }

    if (mr >= 4) {
        if (needMask)
            _mm256_maskstore_ps(&ResMR_NR[3 * ldc], colMask, resAcc11);
        else
            _mm256_storeu_ps(&ResMR_NR[3 * ldc], resAcc11);
    }
}

static inline void computeDotProd(const float *LhsBlockPacked, const float *RhsBlockPacked, size_t kc, __m256 &resAcc00,
                                  __m256 &resAcc01, __m256 &resAcc10, __m256 &resAcc11) {
    for (size_t p = 0; p < kc; p++) {
        // Load one row of B (8 columns)
        __m256 b_vec = _mm256_loadu_ps(&RhsBlockPacked[p * 8]);

        // Broadcast each row of A
        __m256 a0 = _mm256_set1_ps(LhsBlockPacked[p * 4 + 0]);
        __m256 a1 = _mm256_set1_ps(LhsBlockPacked[p * 4 + 1]);
        __m256 a2 = _mm256_set1_ps(LhsBlockPacked[p * 4 + 2]);
        __m256 a3 = _mm256_set1_ps(LhsBlockPacked[p * 4 + 3]);

        // Accumulate: C[i,:] += A[i,k] * B[k,:]
        resAcc00 = _mm256_fmadd_ps(a0, b_vec, resAcc00);
        resAcc01 = _mm256_fmadd_ps(a1, b_vec, resAcc01);
        resAcc10 = _mm256_fmadd_ps(a2, b_vec, resAcc10);
        resAcc11 = _mm256_fmadd_ps(a3, b_vec, resAcc11);
    }
}

template <>
void microKernel<float, 4, 8>(float *ResMR_NR, const float *LhsBlockPacked, const float *RhsBlockPacked,
                              const size_t mr, const size_t nr, const size_t kc, const size_t ldc) {
    __m256 resAcc00, resAcc01, resAcc10, resAcc11;

    if (mr == 4 && nr == 8) {
        loadAcc(ResMR_NR, ldc, resAcc00, resAcc01, resAcc10, resAcc11);
    } else {
        loadAccMasked(ResMR_NR, ldc, mr, nr, resAcc00, resAcc01, resAcc10, resAcc11);
    }

    computeDotProd(LhsBlockPacked, RhsBlockPacked, kc, resAcc00, resAcc01, resAcc10, resAcc11);

    if (mr == 4 && nr == 8) {
        storeAcc(ResMR_NR, ldc, resAcc00, resAcc01, resAcc10, resAcc11);
    } else {
        storeAccMasked(ResMR_NR, ldc, mr, nr, resAcc00, resAcc01, resAcc10, resAcc11);
    }
}

} // namespace gemm_tuned
