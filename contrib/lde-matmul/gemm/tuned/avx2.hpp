#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <immintrin.h>
#include <numeric>
#include <utility>

#include "memory.hpp"
#include "problem.hpp"
#include "tuning.hpp"

namespace gemm_tuned::avx2 {

constexpr size_t FP_MR = 6, FP_NV = 2;
template <typename T> constexpr Blocking FP_BLOCKING = {384, 1920 / sizeof(T)};

constexpr size_t INT_MR = 4, INT_NV = 2;
template <typename T> constexpr Blocking INT_BLOCKING = {512, 1024 / sizeof(T)};

#include "simd_avx2.hpp"

#include "blocked_fp.hpp"

#include "winograd.hpp"

} // namespace gemm_tuned::avx2
