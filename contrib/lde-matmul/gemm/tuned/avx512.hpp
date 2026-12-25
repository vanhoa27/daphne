#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <utility>

#include "ahead.hpp"
#include "memory.hpp"
#include "problem.hpp"
#include "strassen_table.hpp"
#include "tuning.hpp"

// Everything between the pragmas may use AVX-512, and nothing outside does, so
// the library still loads and runs on a CPU without it.
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,bmi2,prfchw")

namespace gemm_tuned::avx512 {

constexpr size_t FP_MR = 6, FP_NV = 4;
constexpr size_t FP_L2_BYTES = 640 << 10, FP_KC = 384;
constexpr bool HAS_WIDE = true;

// The largest number of rows of C for which B is streamed, see few_rows.hpp.
template <typename T> constexpr size_t FP_FEW = sizeof(T) == 4 ? 16 : 10;
// Rows of B the kernels for few rows hold in registers, and how far ahead of
// them the rows are prefetched.
constexpr size_t FP_STREAM_DEPTH = 22, INT_STREAM_DEPTH = 24, STREAM_AHEAD_BYTES = 512;
constexpr size_t INT_MR = 4, INT_NV = 4;
// How far ahead B is prefetched when it is read in place, see wide.hpp, and up to
// what size it is assumed to be in L3.
constexpr size_t WIDE_AHEAD_BYTES = 128, WIDE_L3_BYTES = 16 << 20;
template <typename T> constexpr Blocking INT_BLOCKING = {512, 1024 / sizeof(T)};

// For lambdas, which do not take over the target of the region they are in.
#define TARGET_ISA "avx512f,avx512bw,avx512dq,avx512vl,bmi2,prfchw"

#include "simd_avx512.hpp"

#include "copy.hpp"

#include "winograd_loop_avx512.hpp"

#include "few_rows.hpp"

#include "winograd.hpp"

#include "wide.hpp"

#include "fp_tile_avx512.hpp"

#include "blocked_fp.hpp"

#include "strassen.hpp"

#include "int8_avx512.hpp"

#include "few_columns.hpp"

inline void transposeExactly(const uint8_t *src, size_t srcSkip, size_t rows, size_t cols, uint8_t *dst,
                             size_t dstSkip) {
    transposeBytes(src, srcSkip, rows, cols, dst, dstSkip);
}

#include "direct.hpp"

#undef TARGET_ISA

} // namespace gemm_tuned::avx512

#pragma GCC pop_options
