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

#ifndef INT_TILE
#define INT_TILE 5, 4
#endif
constexpr size_t INT_TILES[] = {INT_TILE}, INT_MR = INT_TILES[0], INT_NV = INT_TILES[1];
template <typename T> constexpr Blocking INT_BLOCKING = {512, 1024 / sizeof(T)};

#include "simd_avx512.hpp"

#include "copy.hpp"

#include "blocked_fp.hpp"

#include "winograd_row_avx512.hpp"

#include "winograd.hpp"

#define TILE1 5, 4
#define TILE2 12, 2
#include "strassen_tiles.hpp"

#include "strassen.hpp"
#undef TILE1
#undef TILE2

#include "int8_avx512.hpp"

} // namespace gemm_tuned::avx512

#pragma GCC pop_options
