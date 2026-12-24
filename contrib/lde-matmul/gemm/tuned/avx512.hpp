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

// Everything between the pragmas may use AVX-512, and nothing outside does, so
// the library still loads and runs on a CPU without it.
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,prfchw")

namespace gemm_tuned::avx512 {

constexpr size_t FP_MR = 14, FP_NV = 2;
template <typename T> constexpr Blocking FP_BLOCKING = {384, 1920 / sizeof(T)};

#include "simd_avx512.hpp"

#include "blocked_fp.hpp"

} // namespace gemm_tuned::avx512

#pragma GCC pop_options
