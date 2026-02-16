#include "gemm_micro_kernel.hpp"
#include "packing.hpp"
#include <cstddef>
#include <cstdint>
#include <runtime/local/datastructures/DenseMatrix.h>

// should be same as gemm
template <typename VT> struct SyrkTraits {
    static constexpr size_t MR = 4;
    static constexpr size_t NR = 4;

    static constexpr size_t MC = MR * 40;  // chunks
    static constexpr size_t NC = NR * 200; // chunks
    static constexpr size_t KC = 512;
};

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

#ifdef MIMD_MACRO_KERNEL_LOOP
#pragma omp parallel for
#endif
                for (size_t jr = 0; jr < nc; jr += NR) {
                    const size_t nr = std::min(NR, nc - jr);
                    for (size_t ir = 0; ir < mc; ir += MR) {
                        const size_t mr = std::min(MR, mc - ir);

                        // If lower corner of block touches lower triangle
                        // we have to compute the block otherwise we can skip it
                        if ((i + ir) < (j + jr))
                            continue;

                        if (p == 0) [[unlikely]] {
                            zeroMicroBlock<VT, MR, NR>(&valuesRes[(i + ir) * ldc + (j + jr)], mr, nr, ldc);
                        }
                        microKernel<VT, MR, NR>(&valuesRes[(i + ir) * ldc + (j + jr)], &lhsBlockPacked[ir * kc],
                                                &rhsBlockPacked[jr * kc], mr, nr, kc, ldc);
                    }
                }
            }
        }
    }

    // mirror the lower triangle to the upper one
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            valuesRes[i * ldc + j] = valuesRes[j * ldc + i];
        }
    }

    // cleanup
    std::free(lhsBlockPacked);
    std::free(rhsBlockPacked);
}
