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

// For a narrow C, where dot products beat packing. But they transpose B first.
template <typename T> bool dotsBeatDirect(const Problem<T> &pr, size_t M, size_t N) {
    constexpr DotCost COST = std::is_same_v<T, float>    ? DotCost{0.5f, 0, 3}
                             : std::is_same_v<T, double> ? DotCost{0.5f, 0, 6}
                             : sizeof(T) == 1            ? DotCost{1.3f, 0, 1}
                             : sizeof(T) == 4            ? DotCost{1.6f, 0.016f, 1}
                                                         : DotCost{1.6f, 0.031f, 3};
    constexpr float START = std::is_same_v<T, double> ? 200 : sizeof(T) == 8 ? 100 : 350;
    constexpr float PACK = std::is_same_v<T, float> ? 1.5f : sizeof(T) == 1 ? 1 : 2;
    if (pr.K * N * sizeof(T) > 800 << 10)
        return true;
    const float pack = contiguousColumn(pr, N) ? 0 : PACK * float(pr.K * N);
    return COST.saved(M, vectorsFor<T>(N), N, pr.K) > START + pack;
}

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
    return M <= 300 && N <= 32 && COST.saved(M, vectorsFor<T>(N), N, K) > -TRANSPOSE * float(K * N);
}

// When preparing anything costs more than it gains. Fitted to some 7000 shapes per type.
struct SmallLimits {
    // KiB of each operand, for any number of rows.
    size_t kibOfA, kibOfB, kibOfC;
    // Few rows, and KiB of B. Only for what FASTEST below does not cover.
    size_t rows, kibForRows;
};
template <typename T>
constexpr SmallLimits SMALL = std::is_floating_point_v<T> ? SmallLimits{1000, 160, 200, 48, 800}
                              : sizeof(T) == 4            ? SmallLimits{1000, 8, 1000, 12, 400}
                                                          : SmallLimits{1000, 4, 1000, 8, 200};

// The same for bytes. Their packed kernel is four times as fast as the direct one, but it
// adds up products in two parts, which only pays off for enough inner indices. Fitted to
// 1500 shapes, 0.994 of the faster driver on average.
inline bool directForBytes(size_t M, size_t N, size_t K) {
    const size_t bytesOfB = K * N, bytesOfC = M * N;
    const bool small = M * K * roundUp(N, 64) <= 64000 || (bytesOfB <= 1 << 10 && bytesOfC <= 128 << 10 && K <= 32);
    const bool flat = K <= 4 ? bytesOfB <= 20 << 10 : K <= 10 && bytesOfC <= 256 << 10;
    const bool few = M <= 8 && bytesOfB <= 128 << 10 && (K >= 8 || bytesOfC <= 64 << 10);
    return small || flat || few;
}

// The fastest driver for up to 128 rows, if B is stored by rows of 4- or 8-byte
// elements: (s)tream, (w)ide, (p)acked or (d)irect. One letter per number of rows, up to
// 4, 8, 12 and so on, one word per size of B: in L2, in L3, in memory. The first three are
// for inner indices that the stream driver takes in one pass over C, the others for more.
// Measured by explore/drivers.py, which prints this table.
constexpr size_t FASTEST_ROWS[] = {4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 128};
constexpr size_t FASTEST_BYTES[] = {900 << 10, 10 << 20};
struct Fastest {
    using Words = const char *[2][std::size(FASTEST_BYTES) + 1];
    // The hardware prefetcher needs long rows of B. Rows a multiple of 512 bytes apart
    // share eight sets of L1 or fewer, and at 2 or 4 KiB, two or one.
    Words shortRows, longRows, collidingRows, sameSetRows;
};
constexpr size_t LONG_ROW = 300, COLLIDING_BYTES = 512, SAME_SET_BYTES = 2048;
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
    const size_t skip = pr.ldb * sizeof(T);
    const auto &words = skip % SAME_SET_BYTES == 0    ? FASTEST<T>.sameSetRows
                        : N < LONG_ROW                ? FASTEST<T>.shortRows
                        : skip % COLLIDING_BYTES == 0 ? FASTEST<T>.collidingRows
                                                      : FASTEST<T>.longRows;
    const bool deep = pr.K > (std::is_floating_point_v<T> ? FP_STREAM_DEPTH : INT_STREAM_DEPTH);
    switch (words[deep][size][rows]) {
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
    if (!pr.transA && pr.transB && (dotsBeatPacked<T>(N, pr.K) || dotsSaveTransposing<T>(M, N, pr.K)))
        return Driver::DOTS;
    if (!pr.transA && !pr.transB && dotsBeatPacked<T>(N, pr.K))
        return dotsBeatDirect(pr, M, N) ? Driver::DOTS : Driver::DIRECT;

    if constexpr (sizeof(T) == 1)
        return directForBytes(M, N, pr.K) ? Driver::DIRECT : Driver::PACKED;

    constexpr SmallLimits MOST = SMALL<T>;
    const size_t bytesOfA = M * pr.K * sizeof(T), bytesOfB = pr.K * N * sizeof(T), bytesOfC = M * N * sizeof(T);
    // A transposed B has to be copied anyway, which makes packing cheaper for integers. And
    // in a part of a wide matrix, short rows of B take more lines, and more pages.
    const bool half = pr.transB ? std::is_integral_v<T> : pr.ldb >= 2 * N;
    if (bytesOfB <= MOST.kibOfB << 10 >> half && bytesOfC <= MOST.kibOfC << 10 && bytesOfA <= MOST.kibOfA << 10)
        return Driver::DIRECT;
    if (M <= 8 && bytesOfB <= 16 << 10)
        return Driver::DIRECT;
    // Flat products of integers are streamed in one pass over C. For floats that only pays
    // if C comes from far away and there is hardly anything to compute, since their packed
    // kernel is fast enough otherwise. Fitted to 400 shapes per type.
    if (M > 8)
        if (std::is_integral_v<T> ? pr.K <= INT_STREAM_DEPTH && N >= 100
                                  : pr.K <= 10 && pr.M * pr.N * sizeof(T) > 4 << 20)
            return Driver::STREAM;
    if (!pr.transB)
        return M <= std::end(FASTEST_ROWS)[-1] ? fastestForFewRows(pr, M, N) : Driver::PACKED;
    // Direct goes over C column by column, which is bad if C is all there is to load.
    const bool few = M <= MOST.rows && bytesOfB <= MOST.kibForRows << 10 && (pr.K >= 8 || bytesOfC <= 64 << 10);
    return few ? Driver::DIRECT : Driver::PACKED;
}

// The kernels that pack B, and share rows with other threads.
template <typename T> void packedTile(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    if constexpr (sizeof(T) == 1) {
        const size_t i0 = share.firstRow(), i1 = share.lastRow();
        if (const size_t levels = int8StrassenLevels(i1 - i0, j1 - j0, pr.K, pr.threads); levels && share.keep())
            return int8StrassenTile(pr, i0, i1, j0, j1, levels);
        int8Tile(pr, share, j0, j1);
    } else if constexpr (std::is_floating_point_v<T>)
        fpDriver(pr, share, j0, j1);
    else
        integerTile(pr, share, j0, j1);
}

// Computes columns [j0, j1) of C on the calling thread, for the rows that share gives it.
template <typename T> void tileAsStored(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    const size_t i0 = share.firstRow(), i1 = share.lastRow(), M = i1 - i0, N = j1 - j0;
    if constexpr (std::is_integral_v<T> && sizeof(T) > 1)
        if (const size_t depth = shortDepth(pr, i0, j0, M, N); depth && share.keep())
            return shortDriver(pr, i0, i1, j0, j1, depth);
    const Driver driver = chooseDriver(pr, M, N);
    if (driver == Driver::PACKED || !share.keep())
        return packedTile(pr, share, j0, j1);

    // Two drivers go over C several times. If other threads write the same rows, the cache
    // lines at the borders of the tile move back and forth each time: float 64x64x3000 ran
    // at a quarter of the speed on 24 threads. So the tile is computed elsewhere.
    const auto severalPasses = [&] {
        if (driver == Driver::STREAM)
            return pr.K > (std::is_floating_point_v<T> ? FP_STREAM_DEPTH : INT_STREAM_DEPTH);
        const size_t copied = depthOfCopies<T>(M, N, pr.K, pr.transB ? roundUp(N, CACHE_LINE / sizeof(T)) : pr.ldb);
        return driver == Driver::DIRECT && pr.K > (copied ? copied : stripVectors() / DirectTiles<T>::NV);
    };
    if (pr.threads > 1 && M * N * sizeof(T) <= 1 << 20 && severalPasses()) {
        static constinit thread_local Scratch scratch;
        Problem<T> alone = pr;
        alone.M = M;
        alone.N = N;
        alone.A = pr.a(i0, 0);
        alone.B = pr.b(0, j0);
        alone.ldc = roundUp(N, CACHE_LINE / sizeof(T)) + CACHE_LINE / sizeof(T);
        alone.C = scratch.get<T>(M * alone.ldc);
        alone.threads = 1;
        RowShare all(0, M);
        avx512::tileAsStored(alone, all, 0, N);
        for (size_t i = 0; i < M; ++i)
            std::memcpy(pr.c(i0 + i, j0), alone.c(i, 0), N * sizeof(T));
        return;
    }
    if (driver == Driver::DOTS)
        fewColumns(pr, i0, i1, j0, j1);
    else if (driver == Driver::DIRECT)
        direct(pr, i0, i1, j0, j1);
    else if constexpr (sizeof(T) > 1) {
        using StreamKernels = std::conditional_t<std::is_floating_point_v<T>, FpStreamKernels<T>, IntStreamKernels<T>>;
        driver == Driver::WIDE ? wideDriver(pr, i0, i1, j0, j1) : fewRows<StreamKernels>(pr, i0, i1, j0, j1);
    }
}
