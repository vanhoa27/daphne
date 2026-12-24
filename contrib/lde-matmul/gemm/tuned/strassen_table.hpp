#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace gemm_tuned {

// Strassen's algorithm as a table: every product is a sum of blocks of A times a
// sum of blocks of B, and is added to some blocks of C.
struct StrassenTerm {
    uint8_t row, column;
    bool minus;
};

struct StrassenProduct {
    struct Sum {
        uint8_t count;
        StrassenTerm terms[4];
    };
    Sum a, b, c;
};

inline constexpr std::array<StrassenProduct, 7> STRASSEN_7 = {{
    {{2, {{0, 0, false}, {1, 1, false}}}, {2, {{0, 0, false}, {1, 1, false}}}, {2, {{0, 0, false}, {1, 1, false}}}},
    {{2, {{1, 0, false}, {1, 1, false}}}, {1, {{0, 0, false}}}, {2, {{1, 0, false}, {1, 1, true}}}},
    {{1, {{0, 0, false}}}, {2, {{0, 1, false}, {1, 1, true}}}, {2, {{0, 1, false}, {1, 1, false}}}},
    {{1, {{1, 1, false}}}, {2, {{1, 0, false}, {0, 0, true}}}, {2, {{0, 0, false}, {1, 0, false}}}},
    {{2, {{0, 0, false}, {0, 1, false}}}, {1, {{1, 1, false}}}, {2, {{0, 1, false}, {0, 0, true}}}},
    {{2, {{1, 0, false}, {0, 0, true}}}, {2, {{0, 0, false}, {0, 1, false}}}, {1, {{1, 1, false}}}},
    {{2, {{0, 1, false}, {1, 1, true}}}, {2, {{1, 0, false}, {1, 1, false}}}, {1, {{0, 0, false}}}},
}};

constexpr StrassenProduct::Sum nestSums(const StrassenProduct::Sum &outer, const StrassenProduct::Sum &inner) {
    StrassenProduct::Sum sum{0, {}};
    for (size_t x = 0; x < outer.count; ++x)
        for (size_t y = 0; y < inner.count; ++y) {
            const StrassenTerm &o = outer.terms[x], &i = inner.terms[y];
            sum.terms[sum.count++] = {static_cast<uint8_t>(2 * o.row + i.row),
                                      static_cast<uint8_t>(2 * o.column + i.column), o.minus != i.minus};
        }
    return sum;
}

// Both levels at once, on a 4 x 4 grid of blocks: 49 products instead of 64.
inline constexpr std::array<StrassenProduct, 49> STRASSEN_49 = [] {
    std::array<StrassenProduct, 49> all{};
    for (size_t x = 0; x < 7; ++x)
        for (size_t y = 0; y < 7; ++y)
            all[7 * x + y] = {nestSums(STRASSEN_7[x].a, STRASSEN_7[y].a), nestSums(STRASSEN_7[x].b, STRASSEN_7[y].b),
                              nestSums(STRASSEN_7[x].c, STRASSEN_7[y].c)};
    return all;
}();

} // namespace gemm_tuned
