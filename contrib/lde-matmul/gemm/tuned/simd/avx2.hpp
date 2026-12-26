#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <immintrin.h>
#include <numeric>
#include <utility>

#include "../memory/ahead.hpp"
#include "../memory/memory.hpp"
#include "../core/problem.hpp"
#include "../threads/share.hpp"
#include "../integer/strassen_table.hpp"
#include "../core/tuning.hpp"

namespace gemm_tuned::avx2 {

constexpr size_t FP_MR = 6, FP_NV = 2, FP_TALL_NV = 0;
constexpr size_t FP_L2_BYTES = 256 << 10, FP_KC = 256;

// Rows of B the kernels for few rows hold in registers, and how far ahead of
// them the rows are prefetched.
constexpr size_t FP_STREAM_DEPTH = 8, INT_STREAM_DEPTH = 8, STREAM_AHEAD_BYTES = 512;
constexpr size_t INT_MR = 4, INT_NV = 2;
template <typename T> constexpr Blocking INT_BLOCKING = {512, 1024 / sizeof(T)};

// For lambdas, which do not take over the target of the region they are in.
#define TARGET_ISA "avx2,fma"

#include "simd_avx2.hpp"

#include "../memory/copy.hpp"

#include "../shapes/few_rows.hpp"

#include "../float/fp_tile_avx2.hpp"

#include "../float/blocked_fp.hpp"

#include "../integer/winograd.hpp"

#include "../integer/strassen.hpp"

#include "../integer/int8_avx2.hpp"

inline void transposeExactly(const uint8_t *src, size_t srcSkip, size_t rows, size_t cols, uint8_t *dst,
                             size_t dstSkip) {
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            dst[j * dstSkip + i] = src[i * srcSkip + j];
}

// The kernels that pack B, and share rows with other threads.
template <typename T> void packedTile(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    if constexpr (sizeof(T) == 1)
        int8Tile(pr, share, j0, j1);
    else if constexpr (std::is_floating_point_v<T>)
        fpDriver(pr, share, j0, j1);
    else
        integerTile(pr, share, j0, j1);
}

// Computes columns [j0, j1) of C on the calling thread, for the rows that share gives it. Few
// rows are streamed.
template <typename T> void tileAsStored(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    const size_t i0 = share.firstRow(), i1 = share.lastRow();
    if constexpr (sizeof(T) > 1) {
        const bool few = share.rowsForChoice<T>() <= (std::is_floating_point_v<T> ? 16 : sizeof(T) == 4 ? 8 : 24);
        if (few && share.helpsInVain<T>())
            return;
        if (few && share.keep()) {
            using Kernels = std::conditional_t<std::is_floating_point_v<T>, FpStreamKernels<T>, IntStreamKernels<T>>;
            return fewRows<Kernels>(pr, i0, i1, j0, j1);
        }
    }
    packedTile(pr, share, j0, j1);
}

#undef TARGET_ISA

} // namespace gemm_tuned::avx2
