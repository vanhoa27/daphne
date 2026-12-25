// Chooses the driver for a tile of C. Included by avx512.hpp inside its namespace and
// target region. All of it is fitted to measurements on one core, and none of it
// affects the result.

enum class Driver {
    DOTS = 1, // few_columns.hpp: dot products of rows of A and packed columns of B
    DIRECT,   // direct.hpp: tiles of C, B in place
    STREAM,   // few_rows.hpp: many rows of B in registers, for all rows of C
    WIDE,     // wide.hpp: C^T, with rows of B in place
    PACKED,   // blocked_fp.hpp, winograd.hpp, strassen.hpp, int8_avx512.hpp
};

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

// And whether they beat the direct driver. They use all lanes for a narrow C, but pack
// B first and have to add up the lanes of every sum.
template <typename T> bool dotsBeatDirect(size_t M, size_t N, size_t K) {
    // Cycles per row of C and inner index: direct for one vector, dot for one element.
    constexpr float VECTOR = std::is_floating_point_v<T> ? 0.45f
                             : sizeof(T) == 1            ? 1.7f
                             : sizeof(T) == 4            ? 1.65f
                                                         : 2.4f;
    constexpr float ELEMENT = std::is_floating_point_v<T> ? sizeof(T) / 128.f
                              : sizeof(T) == 1            ? 0.02f
                              : sizeof(T) == 4            ? 0.09f
                                                          : 0.25f;
    constexpr size_t LANES = sizeof(T) == 1 ? 32 : CACHE_LINE / sizeof(T);
    const float n = N, k = K, saved = VECTOR * k * float(divUp(N, LANES)) - n * (ELEMENT * k + 4);
    return K * N * sizeof(T) > 800 << 10 || float(M) * saved > 250 + k * n;
}

// When preparing anything costs more than it gains. Fitted to 5000 shapes per type.
struct SmallLimits {
    // For any number of rows: KiB of B and C, and the depth.
    size_t kibOfB, kibOfC, depth;
    // Few rows, and KiB of B. Only for what FASTEST below does not cover.
    size_t rows, kibForRows;
};
template <typename T>
constexpr SmallLimits SMALL = std::is_floating_point_v<T> ? SmallLimits{48, 32, SIZE_MAX, 16, 800}
                              : sizeof(T) == 1            ? SmallLimits{2, 128, 32, 8, 128}
                              : sizeof(T) == 4            ? SmallLimits{16, 128, SIZE_MAX, 12, 400}
                                                          : SmallLimits{4, 128, SIZE_MAX, 8, 200};

// The fastest driver for up to 128 rows, if B is stored by rows of 4- or 8-byte
// elements: (s)tream, (w)ide, (p)acked or (d)irect. One letter per number of rows, up to
// 3, 5, 6 and so on, one word per size of B: in L2, small or large part of L3, memory.
// Measured by explore/drivers.py, which prints this table. Letters alternate where it
// matters whether the rows fill whole vectors.
constexpr size_t FASTEST_ROWS[] = {3, 5, 6, 8, 10, 13, 16, 19, 22, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128};
constexpr size_t FASTEST_BYTES[] = {900 << 10, 5 << 20, 16 << 20};
struct Fastest {
    // The hardware prefetcher needs long rows of B. Rows a multiple of 512 bytes apart
    // share few sets of L1.
    const char *shortRows[4], *longRows[4], *collidingRows[4];
};
constexpr size_t LONG_ROW = 300, COLLIDING_BYTES = 512;
template <typename T> inline constexpr Fastest FASTEST = {};
#include "fastest.hpp"

template <typename T> Driver fastestForFewRows(const Problem<T> &pr, size_t M, size_t N) {
    static const size_t INSTEAD = explore("GEMM_FASTEST", 0);
    if (INSTEAD)
        return static_cast<Driver>(INSTEAD);
    size_t size = 0, rows = 0;
    while (size < std::size(FASTEST_BYTES) && pr.K * pr.N * sizeof(T) >= FASTEST_BYTES[size])
        ++size;
    while (M > FASTEST_ROWS[rows])
        ++rows;
    const auto &words = N < LONG_ROW                                  ? FASTEST<T>.shortRows
                        : pr.ldb * sizeof(T) % COLLIDING_BYTES == 0 ? FASTEST<T>.collidingRows
                                                                      : FASTEST<T>.longRows;
    switch (words[size][rows]) {
    case 's':
        return Driver::STREAM;
    case 'w':
        return Driver::WIDE;
    case 'd':
        return Driver::DIRECT;
    default:
        return Driver::PACKED;
    }
}

template <typename T> Driver chooseDriver(const Problem<T> &pr, size_t M, size_t N) {
    static const size_t FORCED = explore("GEMM_DRIVER", 0);
    if (FORCED) {
        const auto driver = static_cast<Driver>(FORCED);
        const bool possible = driver == Driver::DOTS     ? !pr.transA && N <= 32
                              : driver == Driver::WIDE   ? !pr.transB && sizeof(T) > 1
                              : driver == Driver::STREAM ? sizeof(T) > 1
                                                         : true;
        return possible ? driver : Driver::PACKED;
    }
    if (!pr.transA && dotsBeatPacked<T>(N, pr.K))
        return dotsBeatDirect<T>(M, N, pr.K) ? Driver::DOTS : Driver::DIRECT;

    constexpr SmallLimits MOST = SMALL<T>;
    const size_t bytesOfB = pr.K * N * sizeof(T), bytesOfC = M * N * sizeof(T);
    // A transposed B has to be copied anyway, which makes packing cheaper.
    if (bytesOfB <= MOST.kibOfB << 10 >> pr.transB && bytesOfC <= MOST.kibOfC << 10 && pr.K <= MOST.depth)
        return Driver::DIRECT;
    // Flat products are streamed in one pass over C. For floats that only pays if C
    // comes from memory, since their packed kernel is fast enough otherwise.
    if (sizeof(T) > 1 && M > 8)
        if (std::is_integral_v<T> ? pr.K <= INT_STREAM_DEPTH : pr.K <= 14 && pr.M * pr.N * sizeof(T) > 12 << 20)
            return Driver::STREAM;
    if (sizeof(T) > 1 && !pr.transB)
        return M <= std::end(FASTEST_ROWS)[-1] ? fastestForFewRows(pr, M, N) : Driver::PACKED;
    return M <= MOST.rows && bytesOfB <= MOST.kibForRows << 10 && pr.K >= 8 ? Driver::DIRECT : Driver::PACKED;
}

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void tileAsStored(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    const Driver driver = chooseDriver(pr, i1 - i0, j1 - j0);
    if (driver == Driver::DOTS)
        return fewColumns(pr, i0, i1, j0, j1);
    if (driver == Driver::DIRECT)
        return direct(pr, i0, i1, j0, j1);
    if constexpr (sizeof(T) == 1)
        int8Tile(pr, i0, i1, j0, j1);
    else if (driver == Driver::WIDE)
        wideDriver(pr, i0, i1, j0, j1);
    else if constexpr (std::is_floating_point_v<T>)
        driver == Driver::STREAM ? fewRows<FpStreamKernels<T>>(pr, i0, i1, j0, j1) : fpDriver(pr, i0, i1, j0, j1);
    else
        driver == Driver::STREAM ? fewRows<IntStreamKernels<T>>(pr, i0, i1, j0, j1) : integerTile(pr, i0, i1, j0, j1);
}
