#pragma once
#include <cstddef>

// ****************************************************************************
// Fit in cache heuristic helper function
// ****************************************************************************

template <class VT> inline bool fits_in_cache(const size_t M, const size_t N, const size_t K) {
    const size_t lhs_size = M * K * sizeof(VT);
    const size_t rhs_size = K * N * sizeof(VT);
    const size_t res_size = M * N * sizeof(VT);

    constexpr size_t L2_CACHE_SIZE = 3 * 1024 * 1024;

    return (lhs_size + rhs_size + res_size) < L2_CACHE_SIZE;
}

constexpr size_t MR = 4;
constexpr size_t NR = 4;

constexpr size_t MC = MR * 40;
constexpr size_t NC = NR * 200;
constexpr size_t KC = 500;

inline void packPanelB(const float *B, float *blockB_packed, const size_t nr, const size_t kc, const size_t ldb) {
    for (size_t p = 0; p < kc; p++) {
        for (size_t j = 0; j < nr; j++) {
            *blockB_packed++ = B[p * ldb + j];
        }
        for (size_t j = nr; j < NR; j++) {
            *blockB_packed++ = 0;
        }
    }
}

inline void packPanelA(const float *A, float *blockA_packed, const size_t mr, const size_t kc, const size_t lda) {
    for (size_t p = 0; p < kc; p++) {
        for (size_t i = 0; i < mr; i++) {
            *blockA_packed++ = A[i * lda + p];
        }
        for (size_t i = mr; i < MR; i++) {
            *blockA_packed++ = 0;
        }
    }
}

inline void packBlockB(const float *B, float *blockB_packed, const size_t nc, const size_t kc, const size_t ldb) {
#pragma omp parallel for
    for (size_t j = 0; j < nc; j += NR) {
        size_t nr = std::min(NR, nc - j);
        packPanelB(&B[j], &blockB_packed[j * kc], nr, kc, ldb);
    }
}

inline void packBlockA(const float *A, float *blockA_packed, const size_t mc, const size_t kc, const size_t lda) {
#pragma omp parallel for
    for (size_t i = 0; i < mc; i += MR) {
        const size_t mr = std::min(MR, mc - i);
        packPanelA(&A[i * lda], &blockA_packed[i * kc], mr, kc, lda);
    }
}

// inline void microKernelmr_nr(float *blockA_packed, float *blockB_packed, float *C, const size_t mr, const size_t nr,
//                              const size_t kc, const size_t ldc) {
//
//     // we want to first be able to compute a 4x4 block 
//
//     float acc[MR][NR] = {{0.0f}};
//     // MR = 4, NR = 4
//     // Multiply packed blocks
//     for (size_t p = 0; p < kc; ++p) {
//
//         for (size_t i = 0; i < mr; ++i) {
//             float a = blockA_packed[p * MR + i];
//
//             for (size_t j = 0; j < nr; ++j) {
//                 acc[i][j] += a * blockB_packed[p * NR + j];
//             }
//         }
//     }
//
//     // Write back to row-major C
//     for (size_t i = 0; i < mr; ++i) {
//
//         for (size_t j = 0; j < nr; ++j) {
//             C[i * ldc + j] += acc[i][j];
//         }
//     }
// }


inline void microKernelmr_nr(float *blockA_packed, float *blockB_packed, float *C, const size_t mr, const size_t nr,
                             const size_t kc, const size_t ldc) {

    float 
    c00_reg, c01_reg, c02_reg, c03_reg,
    c10_reg, c11_reg, c12_reg, c13_reg,
    c20_reg, c21_reg, c22_reg, c23_reg,
    c30_reg, c31_reg, c32_reg, c33_reg;

    float        a0p_reg,
    a1p_reg,
    a2p_reg,
    a3p_reg;

    c00_reg = {0}, c01_reg = {0}, c02_reg = {0}, c03_reg = {0},
    c10_reg = {0}, c11_reg = {0}, c12_reg = {0}, c13_reg = {0},
    c20_reg = {0}, c21_reg = {0}, c22_reg = {0}, c23_reg = {0},
    c30_reg = {0}, c31_reg = {0}, c32_reg = {0}, c33_reg = {0};

    for (size_t p = 0; p < kc; ++p) {
        a0p_reg = blockA_packed[p * MR + 0];
        a1p_reg = blockA_packed[p * MR + 1];
        a2p_reg = blockA_packed[p * MR + 2];
        a3p_reg = blockA_packed[p * MR + 3];

        c00_reg += a0p_reg * blockB_packed[p * NR + 0]; 
        c01_reg += a0p_reg * blockB_packed[p * NR + 1];
        c02_reg += a0p_reg * blockB_packed[p * NR + 2];
        c03_reg += a0p_reg * blockB_packed[p * NR + 3];

        c10_reg += a1p_reg * blockB_packed[p * NR + 0]; 
        c11_reg += a1p_reg * blockB_packed[p * NR + 1]; 
        c12_reg += a1p_reg * blockB_packed[p * NR + 2]; 
        c13_reg += a1p_reg * blockB_packed[p * NR + 3];

        c20_reg += a2p_reg * blockB_packed[p * NR + 0]; 
        c21_reg += a2p_reg * blockB_packed[p * NR + 1]; 
        c22_reg += a2p_reg * blockB_packed[p * NR + 2]; 
        c23_reg += a2p_reg * blockB_packed[p * NR + 3];

        c30_reg += a3p_reg * blockB_packed[p * NR + 0]; 
        c31_reg += a3p_reg * blockB_packed[p * NR + 1]; 
        c32_reg += a3p_reg * blockB_packed[p * NR + 2]; 
        c33_reg += a3p_reg * blockB_packed[p * NR + 3];
    }

    C[0 * ldc + 0] += c00_reg;   C[1 * ldc + 0] += c10_reg;   C[2 * ldc + 0] += c20_reg;   C[3 * ldc + 0] += c30_reg;
    C[0 * ldc + 1] += c01_reg;   C[1 * ldc + 1] += c11_reg;   C[2 * ldc + 1] += c21_reg;   C[3 * ldc + 1] += c31_reg;
    C[0 * ldc + 2] += c02_reg;   C[1 * ldc + 2] += c12_reg;   C[2 * ldc + 2] += c22_reg;   C[3 * ldc + 2] += c32_reg;
    C[0 * ldc + 3] += c03_reg;   C[1 * ldc + 3] += c13_reg;   C[2 * ldc + 3] += c23_reg;   C[3 * ldc + 3] += c33_reg;
}
