#pragma once

// This code is based on the paper:
// - BLIS: A Framework for Rapidly Instantiating BLAS Functionality

#include <algorithm>
#include <omp.h>

// may want to adjuts based on your CPU-cache sizes
// The idea is that:
// the RhsBlockPacked (KC * MC * sizeof(VT)) should comfortably fit in L3 cache
// the LhsBlockPacked
template <typename VT> struct GemmTraits {
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 4;
    static constexpr size_t MC = MR * 40;
    static constexpr size_t NC = NR * 200;
    static constexpr size_t KC = 512;
};

template <class VT, bool TransA, size_t MR>
inline void packPanelLhs(const VT *lhs, VT *lhsBlockPacked, const size_t mr, const size_t kc, const size_t lda) {
    for (size_t p = 0; p < kc; ++p) {
        VT *dst = lhsBlockPacked + p * MR;
        for (size_t i = 0; i < mr; ++i) {
            if constexpr (TransA) {
                dst[i] = lhs[p * lda + i];
            } else {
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

// by default we always assume the data is in row major, except for if trans is true
template <class VT, bool TransA, size_t MR>
#pragma omp for
inline void packBlockLhs(const VT *lhs, VT *blockA_packed, const size_t mc, const size_t kc, const size_t lda) {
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

// store the acc
#pragma GCC unroll(MR)
    for (size_t i = 0; i < mr; ++i) {
#pragma GCC unroll(NR)
        for (size_t j = 0; j < nr; ++j) {
            ResMR_NR[i * ldc + j] += accRegs[i * NR + j];
        }
    }
}

template <class VT, size_t MR, size_t NR>
inline void macroKernelGEMM_ZeroInit(VT *resMR_NR, VT *lhsBlockPacked, VT *rhsBlockPacked, const size_t mc,
                                     const size_t nc, const size_t kc, const size_t ldc, size_t i, size_t j) {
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

    for (size_t jr = 0; jr < nc; jr += NR) {
        const size_t nr = std::min(NR, nc - jr);
        for (size_t ir = 0; ir < mc; ir += MR) {
            const size_t mr = std::min(MR, mc - ir);
            microKernel<VT, MR, NR>(&resMR_NR[(i + ir) * ldc + (j + jr)], &lhsBlockPacked[ir * kc],
                                    &rhsBlockPacked[jr * kc], mr, nr, kc, ldc);
        }
    }
}

// Here we tile inside of the Macrokernel lhsPackedBlock is shared among threads
// which works well on systems where all cores are close together such as my AMD ryzen Zen 3 laptop CPU
template <class VT, bool TransA, bool TransB>
inline void genericMatMulKernel(const size_t M, const size_t N, const size_t K, VT *valuesRes, const VT *valuesLhs,
                                const VT *valuesRhs, const size_t lda, const size_t ldb, const size_t ldc) {

    using Traits = GemmTraits<VT>;

    constexpr size_t MC = Traits::MC;
    constexpr size_t NC = Traits::NC;
    constexpr size_t KC = Traits::KC;
    constexpr size_t MR = Traits::MR;
    constexpr size_t NR = Traits::NR;

    // allocate cache line sizesd buffers for packing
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

            // pack RhsElements so it is contiguous in memory, row major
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

#pragma omp parallel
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

    std::free(lhsBlockPacked);
    std::free(rhsBlockPacked);
}
