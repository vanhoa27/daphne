#pragma once

// This code is based on the paper:
// - BLIS: A Framework for Rapidly Instantiating BLAS Functionality

#include <algorithm>
#include <omp.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "micro/gemm_micro_kernel.hpp"
#include "packing.hpp"

namespace gemm_tuned {

template <typename VT> struct GemmTraits {
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 4;
    static constexpr size_t MC = MR * 40;
    static constexpr size_t NC = NR * 200;
    static constexpr size_t KC = 512;
};

template <> struct GemmTraits<float> {
    // static constexpr size_t MR = 4;
    // static constexpr size_t NR = 8;
    // static constexpr size_t MC = MR * 40; // 160
    // static constexpr size_t NC = NR * 64; // 512
    // static constexpr size_t KC = 512;
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 8;
    static constexpr size_t MC = MR * 40;
    static constexpr size_t NC = NR * 200;
    static constexpr size_t KC = 512;
};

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

template <class VT, size_t MR, size_t NR>
inline void macroKernelGEMM_ZeroInitParallel(VT *resMR_NR, VT *lhsBlockPacked, VT *rhsBlockPacked, const size_t mc,
                                             const size_t nc, const size_t kc, const size_t ldc, size_t i, size_t j) {
#pragma omp for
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
inline void macroKernelGEMM_Parallel(VT *resMR_NR, VT *lhsBlockPacked, VT *rhsBlockPacked, const size_t mc,
                                     const size_t nc, const size_t kc, const size_t ldc, size_t i, size_t j) {
#pragma omp for
    for (size_t jr = 0; jr < nc; jr += NR) {
        const size_t nr = std::min(NR, nc - jr);
        for (size_t ir = 0; ir < mc; ir += MR) {
            const size_t mr = std::min(MR, mc - ir);
            microKernel<VT, MR, NR>(&resMR_NR[(i + ir) * ldc + (j + jr)], &lhsBlockPacked[ir * kc],
                                    &rhsBlockPacked[jr * kc], mr, nr, kc, ldc);
        }
    }
}

// For bigger systems like the Genoa AMD CPU it performs better to make it so that 
// every thread instance has its own packedLhsBuffer
template <class VT, bool TransA, bool TransB>
inline void genericMatMulKernelMBlockParallel(const size_t M, const size_t N, const size_t K, VT *valuesRes,
                                              const VT *valuesLhs, const VT *valuesRhs, const size_t lda,
                                              const size_t ldb, const size_t ldc) {

    using Traits = GemmTraits<VT>;

    constexpr size_t MC = Traits::MC;
    constexpr size_t NC = Traits::NC;
    constexpr size_t KC = Traits::KC;
    constexpr size_t MR = Traits::MR;
    constexpr size_t NR = Traits::NR;

    const int numThreads = omp_get_max_threads();

    // Allocate one packed rhs buffer (shared, read-only during compute).
    VT *rhsBlockPacked = static_cast<VT *>(std::aligned_alloc(64, NC * KC * sizeof(VT)));

    // Allocate per-thread packed lhs buffers.
    VT **lhsPackedPerThread = new VT *[numThreads];
    for (int t = 0; t < numThreads; ++t) {
        lhsPackedPerThread[t] = static_cast<VT *>(std::aligned_alloc(64, MC * KC * sizeof(VT)));
    }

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

#pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                VT *myLhsPacked = lhsPackedPerThread[tid];

#pragma omp for schedule(dynamic)
                for (size_t i = 0; i < M; i += MC) {
                    const size_t mc = std::min(MC, M - i);
                    const VT *valsLhs;
                    if constexpr (TransA) {
                        valsLhs = &valuesLhs[p * lda + i];
                    } else {
                        valsLhs = &valuesLhs[i * lda + p];
                    }
                    packBlockLhs<VT, TransA, MR>(valsLhs, myLhsPacked, mc, kc, lda);

                    if (p == 0) [[unlikely]] {
                        macroKernelGEMM_ZeroInit<VT, MR, NR>(valuesRes, myLhsPacked, rhsBlockPacked, mc, nc, kc, ldc, i,
                                                             j);
                    } else [[likely]] {
                        macroKernelGEMM<VT, MR, NR>(valuesRes, myLhsPacked, rhsBlockPacked, mc, nc, kc, ldc, i, j);
                    }
                }
            }
        }
    }

    // Cleanup
    for (int t = 0; t < numThreads; ++t) {
        std::free(lhsPackedPerThread[t]);
    }
    delete[] lhsPackedPerThread;

    std::free(rhsBlockPacked);
}

// Here we tile inside of the Macrokernel lhsPackedBlock is shared among threads
// which works well on systems where all cores are close together such as my AMD ryzen Zen 3 laptop CPU
template <class VT, bool TransA, bool TransB>
inline void genericMatMulKernelMacroParallel(const size_t M, const size_t N, const size_t K, VT *valuesRes,
                                             const VT *valuesLhs, const VT *valuesRhs, const size_t lda,
                                             const size_t ldb, const size_t ldc) {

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
            packBlockRhsParallel<VT, TransB, NR>(valsRhs, rhsBlockPacked, nc, kc, ldb);

            for (size_t i = 0; i < M; i += MC) {
                const size_t mc = std::min(MC, M - i);

                const VT *valsLhs;

                if constexpr (TransA) {
                    valsLhs = &valuesLhs[p * lda + i];
                } else {
                    valsLhs = &valuesLhs[i * lda + p];
                }
                packBlockLhsParallel<VT, TransA, MR>(valsLhs, lhsBlockPacked, mc, kc, lda);

#pragma omp parallel
                {

                    if (p == 0) [[unlikely]] {
                        macroKernelGEMM_ZeroInitParallel<VT, MR, NR>(valuesRes, lhsBlockPacked, rhsBlockPacked, mc, nc, kc, ldc,
                                                             i, j);
                    } else [[likely]] {
                        macroKernelGEMM_Parallel<VT, MR, NR>(valuesRes, lhsBlockPacked, rhsBlockPacked, mc, nc, kc, ldc, i, j);
                    }
                }
            }
        }
    }

    std::free(lhsBlockPacked);
    std::free(rhsBlockPacked);
}

// DenseMatrix entry points for the two drivers, see https://arxiv.org/pdf/1609.00076v1.
// Logical op(A) is M x K and op(B) is K x N; a transposed operand is stored
// the other way round, so its dimensions are read swapped.
template <typename VT, bool TransA, bool TransB>
inline void gemm_blis_lhs_per_thread(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = TransA ? lhs->getNumCols() : lhs->getNumRows();
    const size_t K = TransA ? lhs->getNumRows() : lhs->getNumCols();
    const size_t N = TransB ? rhs->getNumRows() : rhs->getNumCols();

    genericMatMulKernelMBlockParallel<VT, TransA, TransB>(M, N, K, res->getValues(), lhs->getValues(), rhs->getValues(),
                                                          lhs->getRowSkip(), rhs->getRowSkip(), res->getRowSkip());
}

template <typename VT, bool TransA, bool TransB>
inline void gemm_blis_lhs_shared(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = TransA ? lhs->getNumCols() : lhs->getNumRows();
    const size_t K = TransA ? lhs->getNumRows() : lhs->getNumCols();
    const size_t N = TransB ? rhs->getNumRows() : rhs->getNumCols();

    genericMatMulKernelMacroParallel<VT, TransA, TransB>(M, N, K, res->getValues(), lhs->getValues(), rhs->getValues(),
                                                         lhs->getRowSkip(), rhs->getRowSkip(), res->getRowSkip());
}

} // namespace gemm_tuned
