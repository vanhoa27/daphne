#pragma once

#include <algorithm>
#include <omp.h>
#include <runtime/local/datastructures/DenseMatrix.h>

// This code is based on the algorithm as presented in the paper:
// - BLIS: A Framework for Rapidly Instantiating BLAS Functionality
// - Blog post: https://salykova.github.io/matmul-cpu

/**
 * @brief BLIS-style Tiling-Constants
 *
 * @tparam width of the
 * @tparam width of the
 * @tparam width of the
 * @tparam width of the
 * The idea is that:
 * - the RhsBlockPacked (KC * NC * sizeof(VT)) should comfortably fit in L3-Cache
 * - the LhsBlockPacked (MC * KC * sizeof(VT)) should fit in L2-Cache
 * - LhsPanel (MR * KC * sizeof(VT)) should fit in L1-Cache
 *
 * to encourage autovectorization it is important that MR, NR, MC, NC, KC are
 * compile time constants
 * For a more detailed look: https://github.com/flame/blislab/blob/master/tutorial.pdf
 */
template <typename VT> struct GemmTraits {
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 4;
    static constexpr size_t MC = MR * 40;
    static constexpr size_t NC = NR * 200;
    static constexpr size_t KC = 512;
};

// should be same as gemm
template <typename VT> struct SyrkTraits {
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 4;

    static constexpr size_t MC = MR * 40;  // chunks
    static constexpr size_t NC = NR * 200; // chunks
    static constexpr size_t KC = 512;
};

/**
 * @brief Packs a panel of the Lhs-Matrix into contiguous
 * block column-major order, zero-padding up to MR.
 *
 * @tparam VT ValueType of the Matrix Elements.
 * @tparam TransA Whether the Matrix is to be treated as transposed
 * @tparam MR Register-block height (compile-time upper bound on mr).
 *
 * @param lhs Matrix to pack
 * @param lhsBlockPacked packing buffer
 * @param mr Panel width (if mr < MR, remainder zero padded)
 * @param kc Panel depth
 * @param lda Leading Dimension of Lhs
 */
template <class VT, bool TransA, size_t MR>
inline void packPanelLhs(const VT *lhs, VT *lhsBlockPacked, const size_t mr, const size_t kc, const size_t lda) {
    for (size_t p = 0; p < kc; ++p) {
        VT *dst = lhsBlockPacked + p * MR;
        for (size_t i = 0; i < mr; ++i) {
            if constexpr (TransA) { // traverse matrix column-major
                dst[i] = lhs[p * lda + i];
            } else { // traverse matrix row-major
                dst[i] = lhs[i * lda + p];
            }
        }

        // zero pad the rest to avoid reading of garbage values when unaligned
#pragma GCC unroll(MR)
        for (size_t j = mr; j < MR; ++j) {
            dst[j] = 0;
        }
    }
}

/**
 * @brief Packs an MCxKC block of Lhs by packing MR-wide panels.
 *
 * @tparam VT ValueType of the Matrix Elements.
 * @tparam TransA Whether the Matrix should be treated as
 * transposed
 * @tparam MR Register-block width.
 */
template <class VT, bool TransA, size_t MR>
inline void packBlockLhs(const VT *lhs, VT *blockA_packed, const size_t mc, const size_t kc, const size_t lda) {
#ifdef MIMD_MACRO_KERNEL_LOOP
#pragma omp parallel for
#endif
    for (size_t i = 0; i < mc; i += MR) {
        const size_t mr = std::min(MR, mc - i);
        if constexpr (TransA) {
            packPanelLhs<VT, TransA, MR>(&lhs[i], &blockA_packed[i * kc], mr, kc, lda);
        } else {
            packPanelLhs<VT, TransA, MR>(&lhs[i * lda], &blockA_packed[i * kc], mr, kc, lda);
        }
    }
}

/**
 * @brief Packs a panel of the Rhs-Matrix into contiguous
 * block column-major order, zero-padding up to NR.
 *
 * @tparam VT ValueType of the Matrix Elements.
 * @tparam TransB Whether the Matrix is to be treated as transposed
 * @tparam MR Register-block height (compile-time upper bound on mr).
 *
 * @param lhs Matrix to pack
 * @param rhsBlockPacked packing buffer
 * @param mr Panel width (if nr < NR, remainder zero padded)
 * @param kc Panel depth
 * @param ldb Leading Dimension of Ths
 */
template <class VT, bool TransB, size_t NR>
inline void packPanelRhs(const VT *rhs, VT *rhsBlockPacked, const size_t nr, const size_t kc, const size_t ldb) {
    for (size_t p = 0; p < kc; p++) {
        VT *dst = rhsBlockPacked + p * NR;
        for (size_t j = 0; j < nr; j++) {
            if constexpr (TransB) {
                dst[j] = rhs[j * ldb + p];
            } else {
                dst[j] = rhs[p * ldb + j];
            }
        }
#pragma GCC unroll(NR)
        for (size_t j = nr; j < NR; j++) {
            dst[j] = 0;
        }
    }
}

/**
 * @brief Packs an KCxNC block of Rhs by packing NR-wide panels.
 *
 * @tparam VT ValueType of the Matrix Elements.
 * @tparam TransB Whether the Matrix is to be treated as transposed
 * @tparam NR Register-block width.
 */
template <class VT, bool TransB, size_t NR>
inline void packBlockRhs(const VT *rhs, VT *rhsBlockPacked, const size_t nc, const size_t kc, const size_t ldb) {
#ifdef MIMD_MACRO_KERNEL_LOOP
#pragma omp for
#endif

    for (size_t j = 0; j < nc; j += NR) {
        size_t nr = std::min(NR, nc - j);

        if constexpr (TransB) {
            packPanelRhs<VT, TransB, NR>(&rhs[j * ldb], &rhsBlockPacked[j * kc], nr, kc, ldb);
        } else {
            packPanelRhs<VT, TransB, NR>(&rhs[j], &rhsBlockPacked[j * kc], nr, kc, ldb);
        }
    }
}

/**
 * @brief Zeros an MRxNR micro-tile in the result matrix
 *
 * @param ResMR_NR result micro-tile to zero
 * @param mr Tile height (<= MR).
 * @param nr Tile width (<= NR).
 * @param ldc leading Dimension of the result matrix
 */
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

/**
 * @brief MRxNR micro-kernel, accumulates kc outer-products
 * from packed Lhs/Rhs panels into the result micro-tile.
 */
template <class VT, size_t MR, size_t NR>
void microKernel(VT *ResMR_NR, const VT *LhsBlockPacked, const VT *RhsBlockPacked, const size_t mr, const size_t nr,
                 const size_t kc, const size_t ldc) {
    std::array<VT, MR * NR> accRegs;
    std::array<VT, MR> lhsRegs;

    // we use unroll to force autovectorization for contstants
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

// store the acc into the res micro-tile
#pragma GCC unroll(MR)
    for (size_t i = 0; i < mr; ++i) {
#pragma GCC unroll(NR)
        for (size_t j = 0; j < nr; ++j) {
            ResMR_NR[i * ldc + j] += accRegs[i * NR + j];
        }
    }
}

/**
 * @brief Macro-kernel with zero-init for the first KC-slice.
 * Zeros then accumulates an MCxNC tile from packed blocks.
 */
template <class VT, size_t MR, size_t NR>
inline void macroKernelGEMM_ZeroInit(VT *resMR_NR, VT *lhsBlockPacked, VT *rhsBlockPacked, const size_t mc,
                                     const size_t nc, const size_t kc, const size_t ldc, size_t i, size_t j) {

#ifdef MIMD_MACRO_KERNEL_LOOP
#pragma omp for
#endif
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

/**
 * @brief Macro-kernel for subsequent KC-slices.
 * Accumulates into an already-initialized MCxNC result micro-tile.
 */
template <class VT, size_t MR, size_t NR>
inline void macroKernelGEMM(VT *resMR_NR, VT *lhsBlockPacked, VT *rhsBlockPacked, const size_t mc, const size_t nc,
                            const size_t kc, const size_t ldc, size_t i, size_t j) {

#ifdef MIMD_MACRO_KERNEL_LOOP
#pragma omp for
#endif
    for (size_t jr = 0; jr < nc; jr += NR) {
        const size_t nr = std::min(NR, nc - jr);
        for (size_t ir = 0; ir < mc; ir += MR) {
            const size_t mr = std::min(MR, mc - ir);
            microKernel<VT, MR, NR>(&resMR_NR[(i + ir) * ldc + (j + jr)], &lhsBlockPacked[ir * kc],
                                    &rhsBlockPacked[jr * kc], mr, nr, kc, ldc);
        }
    }
}

/**
 * @brief BLIS-style generic matrix multiplication (GEMM).
 *
 * Computes Res += Lhs * Rhs using a 3-loop tiling strategy
 * (NC, KC, MC) with packed buffers and an MRxNR micro-kernel.
 * Lhs is packed column-major, Rhs row-major.
 *
 * @tparam VT ValueType of the Matrix Elements.
 * @tparam TransA Whether Lhs should be treated as transposed.
 * (column-major).
 * @tparam TransB Whether Rhs should be treated as transposed
 * (row-major).
 */
template <class VT, bool TransA, bool TransB>
inline void genericMatMulKernel(const size_t M, const size_t N, const size_t K, VT *valuesRes, const VT *valuesLhs,
                                const VT *valuesRhs, const size_t lda, const size_t ldb, const size_t ldc) {

    using Traits = GemmTraits<VT>;

    constexpr size_t MC = Traits::MC;
    constexpr size_t NC = Traits::NC;
    constexpr size_t KC = Traits::KC;
    constexpr size_t MR = Traits::MR;
    constexpr size_t NR = Traits::NR;

    // allocate cache line aligned buffers for packing
    VT *lhsBlockPacked = static_cast<VT *>(std::aligned_alloc(64, MC * KC * sizeof(VT)));
    VT *rhsBlockPacked = static_cast<VT *>(std::aligned_alloc(64, NC * KC * sizeof(VT)));

    for (size_t j = 0; j < N; j += NC) {
        const size_t nc = std::min(NC, N - j);

        for (size_t p = 0; p < K; p += KC) {
            const size_t kc = std::min(KC, K - p);

            const VT *valsRhs;

            // alternatve physical access based on if we transpose or not
            if constexpr (TransB) {
                valsRhs = &valuesRhs[j * ldb + p];
            } else {
                valsRhs = &valuesRhs[p * ldb + j];
            }

            // pack RhsElements so it is contiguous in memory, row-major
            packBlockRhs<VT, TransB, NR>(valsRhs, rhsBlockPacked, nc, kc, ldb);

            for (size_t i = 0; i < M; i += MC) {
                const size_t mc = std::min(MC, M - i);

                const VT *valsLhs;

                if constexpr (TransA) {
                    valsLhs = &valuesLhs[p * lda + i];
                } else {
                    valsLhs = &valuesLhs[i * lda + p];
                }

                // pack lhsElememnts so it is contiguous in memory, column-major
                packBlockLhs<VT, TransA, MR>(valsLhs, lhsBlockPacked, mc, kc, lda);

#ifdef MIMD_MACRO_KERNEL_LOOP
#pragma omp parallel
#endif
                {

                    if (p == 0) [[unlikely]] {
                        macroKernelGEMM_ZeroInit<VT, MR, NR>(valuesRes, lhsBlockPacked, rhsBlockPacked, mc, nc, kc, ldc,
                                                             i, j);
                    } else [[likely]] {
                        macroKernelGEMM<VT, MR, NR>(valuesRes, lhsBlockPacked, rhsBlockPacked, mc, nc, kc, ldc, i, j);
                    }
                }
            }
        }
    }

    // cleanup
    std::free(lhsBlockPacked);
    std::free(rhsBlockPacked);
}

/**
 * @brief BLIS-style SYRK
 *
 * Computes Res += Lhs * Rhs using a 3-loop tiling strategy
 * (NC, KC, MC) with packed buffers and an MRxNR micro-kernel.
 * Lhs is packed column-major, Rhs row-major. For SYRK we can
 * skip computing most of the lower triangle
 *
 * @tparam VT ValueType of the Matrix Elements.
 * @tparam TransLeft whether the left or right matrix
 * is treated as tranposed
 */
template <class VT, bool TransLeft>
inline void generic_syrk(VT *valuesRes, const VT *valuesArg, const size_t N, const size_t K, const size_t lda,
                         const size_t ldc) {

    using Traits = SyrkTraits<VT>;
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

            if constexpr (!TransLeft) {
                valsRhs = &valuesArg[j * lda + p];
            } else {
                valsRhs = &valuesArg[p * lda + j];
            }

            // right block
            packBlockRhs<VT, !TransLeft, NR>(valsRhs, rhsBlockPacked, nc, kc, lda);

            for (size_t i = 0; i < N; i += MC) {
                const size_t mc = std::min(MC, N - i);

                const VT *valsLhs;

                if constexpr (TransLeft) {
                    valsLhs = &valuesArg[p * lda + i];
                } else {
                    valsLhs = &valuesArg[i * lda + p];
                }

                // pack left
                packBlockLhs<VT, TransLeft, MR>(valsLhs, lhsBlockPacked, mc, kc, lda);

                for (size_t jr = 0; jr < nc; jr += NR) {
                    const size_t nr = std::min(NR, nc - jr);
                    for (size_t ir = 0; ir < mc; ir += MR) {
                        const size_t mr = std::min(MR, mc - ir);

                        // If lower corner of block touches lower triangle
                        // we have to compute the block otherwise we can skip it
                        if ((i + ir) > (j + jr + nr - 1))
                            continue;

#ifdef MIMD_MACRO_KERNEL_LOOP
#pragma omp parallel
#endif
                        {
                            if (p == 0) [[unlikely]] {
                                zeroMicroBlock<VT, MR, NR>(&valuesRes[(i + ir) * ldc + (j + jr)], mr, nr, ldc);
                            } else {
                                microKernel<VT, MR, NR>(&valuesRes[(i + ir) * ldc + (j + jr)], &lhsBlockPacked[ir * kc],
                                                        &rhsBlockPacked[jr * kc], mr, nr, kc, ldc);
                            }
                        }
                    }
                }
            }
        }
    }

    // mirror the lower triangle to the upper one
    for (size_t j = 0; j < N; ++j) {
        for (size_t i = j + 1; i < N; ++i) {
            valuesRes[j * ldc + i] = valuesRes[i * ldc + j];
        }
    }

    // cleanup
    std::free(lhsBlockPacked);
    std::free(rhsBlockPacked);
}
