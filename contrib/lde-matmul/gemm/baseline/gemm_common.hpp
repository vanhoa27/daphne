#pragma once

#include <algorithm>
#include <cstddef>

// res may be a view whose rows are ldc apart with ldc > N; one memset over
// M * N elements would leave the tail rows dirty and clear the gaps instead.
template <typename VT> inline void gemm_zero_result(VT *valuesRes, size_t M, size_t N, size_t ldc) {
    for (size_t m = 0; m < M; ++m)
        std::fill_n(valuesRes + m * ldc, N, VT(0));
}
