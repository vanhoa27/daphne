#pragma once

// When dot products of rows of A and columns of B are the fastest way, see few_columns.hpp. All of
// it is fitted to measurements on one core.

#include <cstddef>
#include <type_traits>

#include "../memory/memory.hpp"

namespace gemm_tuned {

// For a narrow C: whether dot products beat packing. Adding up lanes takes a fixed time
// per row, so it needs a certain depth. Fitted to 1 to 32 columns and 16 to 4000 inner
// indices.
template <typename T> bool dotsBeatPacked(size_t N, size_t K) {
    struct Limit {
        size_t columns, depth;
    };
    constexpr Limit LIMIT = std::is_same_v<T, float>    ? Limit{10, 30}
                            : std::is_same_v<T, double> ? Limit{6, 30}
                            : sizeof(T) == 1            ? Limit{28, 300}
                            : sizeof(T) == 4            ? Limit{24, 100}
                                                        : Limit{12, 30};
    return N * (K + LIMIT.depth) <= LIMIT.columns * K;
}

// Estimates in cycles for comparing dot products with the direct driver. They use all
// lanes even for a narrow C, but have to add up the lanes of every sum. Per row of C and
// inner index, for a vector of columns or for one column, then per sum. Fitted to 4000
// shapes per type and transpose with sides of 1 to 400.
struct DotCost {
    float direct, dots, reduce;
    float saved(size_t M, float vectors, float n, float k) const {
        return float(M) * (direct * k * vectors - n * (dots * k + reduce));
    }
};
template <typename T> float vectorsFor(size_t N) { return divUp(N, sizeof(T) == 1 ? 32 : CACHE_LINE / sizeof(T)); }

// If B is transposed, its columns are contiguous like the rows of A. Then it is every
// other way that has to transpose one of the two, and dot products are up to 6 times as
// fast for small shapes that are deep enough.
template <typename T> bool dotsSaveTransposing(size_t M, size_t N, size_t K) {
    constexpr DotCost COST = std::is_same_v<T, float>    ? DotCost{0.85f, 0.062f, 4}
                             : std::is_same_v<T, double> ? DotCost{0.4f, 0.031f, 4}
                             : sizeof(T) == 1            ? DotCost{0.85f, 0.062f, 6}
                             : sizeof(T) == 4            ? DotCost{0.85f, 0.062f, 2}
                                                         : DotCost{0.5f, 0.062f, 1};
    constexpr float TRANSPOSE = sizeof(T) == 1 ? 2 : sizeof(T) == 4 ? 0.5f : 0;
    // That is only true for floats if both operands fit L2 easily. Double 134x20x3785 does 5.0
    // products per cycle this way, and 10.1 with B packed.
    if (std::is_floating_point_v<T> && (M + N) * K * sizeof(T) > 200 << 10)
        return false;
    return M <= 300 && N <= 32 && COST.saved(M, vectorsFor<T>(N), N, K) > -TRANSPOSE * float(K * N);
}

// Whether one of these applies, for A stored by rows.
template <typename T> bool dotsAreFastest(size_t M, size_t N, size_t K, bool transB) {
    return dotsBeatPacked<T>(N, K) || (transB && dotsSaveTransposing<T>(M, N, K));
}

} // namespace gemm_tuned
