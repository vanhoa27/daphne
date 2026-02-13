#pragma once

#include <array>
#include <cstddef>
#include <immintrin.h>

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
