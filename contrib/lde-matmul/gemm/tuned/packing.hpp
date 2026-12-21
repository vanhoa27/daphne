#pragma once

#include <algorithm>
#include <omp.h>

namespace gemm_tuned {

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
#pragma GCC unroll(MR)
        for (size_t j = mr; j < MR; ++j) {
            dst[j] = 0;
        }
    }
}

// by default we always assume the data is in row major, except for if trans is true
template <class VT, bool TransA, size_t MR>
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

// by default we always assume the data is in row major, except for if trans is true
template <class VT, bool TransA, size_t MR>
inline void packBlockLhsParallel(const VT *lhs, VT *blockA_packed, const size_t mc, const size_t kc, const size_t lda) {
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
    for (size_t j = 0; j < nc; j += NR) {
        size_t nr = std::min(NR, nc - j);

        if constexpr (TransB) {
            packPanelRhs<VT, TransB, NR>(&rhs[j * ldb], &rhsBlockPacked[j * kc], nr, kc, ldb);
        } else {
            packPanelRhs<VT, TransB, NR>(&rhs[j], &rhsBlockPacked[j * kc], nr, kc, ldb);
        }
    }
}

template <class VT, bool TransB, size_t NR>
inline void packBlockRhsParallel(const VT *rhs, VT *rhsBlockPacked, const size_t nc, const size_t kc, const size_t ldb) {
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

} // namespace gemm_tuned
