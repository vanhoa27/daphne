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

constexpr size_t INT_MR = 4, INT_NV = 2;
template <typename T> constexpr Blocking INT_BLOCKING = {512, 1024 / sizeof(T)};

#include "simd_avx2.hpp"

#include "copy.hpp"

#include "blocked_fp.hpp"

#include "winograd.hpp"

#define TILE1 4, 2
#define TILE2 4, 2
#include "strassen_tiles.hpp"

#include "strassen.hpp"
#undef TILE1
#undef TILE2

#include "int8_avx2.hpp"

} // namespace gemm_tuned::avx2
