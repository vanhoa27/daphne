#pragma once
#include <algorithm>
#include <cstddef>

// ****************************************************************************
// Fit in cache heuristic helper function
// ****************************************************************************

template <class VT> inline bool fits_in_cache(const size_t M, const size_t N, const size_t K) {
    const size_t lhs_size = M * K * sizeof(VT);
    const size_t rhs_size = K * N * sizeof(VT);
    const size_t res_size = M * N * sizeof(VT);

    constexpr size_t L2_CACHE_SIZE = 3 * 1024 * 1024;

    return (lhs_size + rhs_size + res_size) < L2_CACHE_SIZE;
}
