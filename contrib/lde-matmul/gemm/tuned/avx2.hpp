#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <immintrin.h>
#include <numeric>
#include <utility>

#include "ahead.hpp"
#include "memory.hpp"
#include "problem.hpp"
#include "strassen_table.hpp"
#include "tuning.hpp"

namespace gemm_tuned::avx2 {

constexpr size_t FP_MR = 6, FP_NV = 2;
constexpr size_t FP_L2_BYTES = 256 << 10, FP_KC = 256;
constexpr bool FP_HAS_WIDE = false;

// The largest number of rows of C for which B is streamed, see few_rows.hpp.
template <typename T> constexpr size_t FP_FEW = 16;
// Rows of B the kernels for few rows hold in registers, and how far ahead of
// them the rows are prefetched.
constexpr size_t FP_STREAM_DEPTH = 8, INT_STREAM_DEPTH = 8, STREAM_AHEAD_BYTES = 512;
constexpr size_t INT_MR = 4, INT_NV = 2;
template <typename T> constexpr Blocking INT_BLOCKING = {512, 1024 / sizeof(T)};

// For lambdas, which do not take over the target of the region they are in.
#define TARGET_ISA "avx2,fma"

#include "simd_avx2.hpp"

#include "copy.hpp"

#include "winograd_tile_avx2.hpp"

#include "few_rows.hpp"

#include "fp_tile_avx2.hpp"

#include "blocked_fp.hpp"

#include "winograd.hpp"

#include "strassen.hpp"

#include "int8_avx2.hpp"

inline void transposeExactly(const uint8_t *src, size_t srcSkip, size_t rows, size_t cols, uint8_t *dst,
                             size_t dstSkip) {
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            dst[j * dstSkip + i] = src[i * srcSkip + j];
}

#undef TARGET_ISA

} // namespace gemm_tuned::avx2
