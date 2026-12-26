#pragma once

// How a product is divided among threads.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

#include "cores.hpp"
#include "../memory/memory.hpp"
#include "../core/problem.hpp"
#include "../core/tuning.hpp"

namespace gemm_tuned {

// Columns are cut between whole vectors, and for int8 between whole tiles, which
// always compute 64 columns.
template <typename T> constexpr size_t COLUMN_UNIT = CACHE_LINE / sizeof(T);

// Where a part of the columns starts. All cuts are so many columns, less than a vector,
// further to the left.
template <typename T> size_t columnCut(size_t N, size_t part, size_t parts, size_t lead = 0) {
    const size_t cut = divUp(N + lead, COLUMN_UNIT<T>) * part / parts * COLUMN_UNIT<T>;
    return std::min(N, cut - std::min(cut, lead));
}

// How much further to the left the cuts have to be to separate threads at cache lines of
// C, so that no two of them write to the same one. Zero if that would give a thread an
// additional vector, which costs more.
template <typename T> size_t leadToLines(const Problem<T> &pr, size_t parts) {
    const size_t lead = reinterpret_cast<uintptr_t>(pr.C) % CACHE_LINE / sizeof(T);
    // Then at least every other row starts like the first.
    const bool rowsAlike = pr.ldc * sizeof(T) % (CACHE_LINE / 2) == 0;
    const auto most = [&](size_t columns) { return divUp(divUp(columns, COLUMN_UNIT<T>), parts); };
    return parts > 1 && rowsAlike && most(pr.N + lead) <= most(pr.N) ? lead : 0;
}

// How a product is divided among rows * cols * depths threads: C into tiles, and the
// inner indices of each tile into parts. All but the first of these add up their own
// copy of the tile, and the copies are added at the end.
struct ThreadGrid {
    size_t rows, cols, depths = 1;
};

// Chooses how many threads to use, at most so many, and how, by estimating the cycles
// each way takes: the arithmetic, and a cost per byte that a thread has to load.
//
// The constants are the same for all types, but one pair. They are fitted to 27000 timings:
// 230 random shapes of 3e5 to 1.5e10 products and squares of 64 to 4096, each divided in 16
// to 30 ways among up to 24 threads. The choice reaches 97% of the best way for small shapes
// of floats, 93% of doubles, and 94 to 98% for the others, on average.
//
// The costs of transposed operands are fitted to 10000 more timings on 8 and 24 threads.
template <typename T>
ThreadGrid estimateGrid(size_t most, size_t M, size_t N, size_t K, bool transA = false, bool transB = false) {
    static const size_t ROWS = explore("GEMM_ROWS", 0), THREADS = explore("GEMM_THREADS", 0);
    static const size_t DEPTHS = explore("GEMM_DEPTHS", 1);
    if (THREADS || ROWS || DEPTHS > 1) {
        const size_t rows = ROWS ? ROWS : 1;
        return {rows, std::max((THREADS ? THREADS : most) / rows / DEPTHS, size_t(1)), DEPTHS};
    }
    // Starting threads and waiting for the last one.
    static const double START = double(explore("GEMM_START", 1));
    const auto overheadOf = [](double threads) { return START * (6600 + 33 * threads * threads); };

    // All in floating point: a 64-bit integer division takes 40 cycles, and a small
    // product only a few thousand.
    constexpr double ROWS_AT_ONCE = std::is_floating_point_v<T> || sizeof(T) == 1 ? 6 : 4;
    constexpr double SOCKET_CORES = 12, SOCKET_BYTES = 35e6, BYTES = sizeof(T);
    const double units = std::ceil(double(N) / COLUMN_UNIT<T>);
    const double allOfA = double(M) * K * BYTES, allOfB = double(N) * K * BYTES, allOfC = double(M) * N * BYTES;
    const auto cyclesOf = [&](double r, double c, double d) {
        const double rows = std::ceil(std::ceil(double(M) / r) / ROWS_AT_ONCE) * ROWS_AT_ONCE;
        const double vectors = std::ceil(units / c), cols = vectors * COLUMN_UNIT<T>, depth = double(K) / d;
        // Threads next to each other share a depth first, then a column of the grid. What
        // the threads of one socket load together may fit its caches, L2 included.
        const bool sockets = r * c * d > SOCKET_CORES;
        const double socketA = sockets && (d > 1 || c == 1) ? 0.5 * allOfA : allOfA;
        const double socketB = sockets && (d > 1 || c > 1) ? 0.5 * allOfB : allOfB;
        const double socketC = sockets ? 0.5 * d * allOfC : d * allOfC;
        const double full = (socketA + socketB + socketC) / SOCKET_BYTES;
        // From memory it takes longer, but threads that need the same bytes at about the
        // same time share the cost.
        const double far = full * full / (1 + full * full);
        // A thread copies the rows of a transposed A that it needs, whoever else does so.
        const double perA = 0.05 + far * (0.16 + 3.4 / c) + (transA ? 0.8 : 0);
        // A small part of B stays in L2 from one call to the next, or needs no packing.
        // Nothing is computed while B is packed, which hurts the fast float kernels most.
        const bool smallB = cols * depth * BYTES <= 250 << 10;
        const double perB = (std::is_floating_point_v<T> ? (smallB ? 0.014 : 0.26) : (smallB ? 0.13 : 0.18)) +
                            far * 3.7 / r + (transB ? 0.3 : 0);
        // C is loaded again for every further block of inner indices. Then copies are added.
        const double perC = 0.09 + 0.4 * std::max(0.0, depth / 384 - 1) + (d > 1 ? 1.4 : 0);
        // The hardware prefetcher runs past the end of a row into the columns of the next
        // thread, which then has to fetch its own lines of C back before it can write them.
        const double borders = c > 1 ? rows * (125 + 27 * vectors) : 0;
        // Columns of threads cut the rows of B, and in every piece from memory the hardware
        // prefetcher has to start again. If B is transposed, a thread has whole rows of it. This is
        // fitted to products with few rows, where B is most of what is loaded. With more rows it
        // made no difference.
        const double pieces = c > 1 && !transB && M <= 300 ? 800 * far * depth : 0;
        const double narrow = vectors == 1 ? 1.15 : vectors == 2 ? 1.04 : 1;
        return rows * cols * depth / PRODUCTS_PER_CYCLE<T> * narrow + borders + pieces +
               BYTES * (rows * depth * perA + cols * depth * perB + rows * cols * perC);
    };

    const double alone = cyclesOf(1, 1, 1);
    if (alone <= overheadOf(2))
        return {1, 1};
    ThreadGrid best{1, 1};
    double least = alone;
    // Trying to divide the inner indices takes a microsecond.
    const bool large = alone > 2e6;
    const auto consider = [&](unsigned threads) {
        const double overhead = overheadOf(threads);
        if (alone / threads + overhead >= least)
            return;
        for (unsigned d = 1; d <= (large ? threads : 1); ++d) {
            // The copies must not take too much memory.
            if (threads % d || (d > 1 && (K < 64 * d || (d - 1) * allOfC > 128e6)))
                continue;
            for (unsigned r = 1; r <= threads / d; ++r) {
                if (threads / d % r)
                    continue;
                const unsigned c = threads / d / r;
                const double cycles = cyclesOf(r, c, d) + overhead;
                if (cycles < least) {
                    least = cycles;
                    best = {r, c, d};
                }
            }
        }
    };
    if (most > 1)
        consider(unsigned(most));
    // Fewer threads can only pay off for small products. More than half of them do
    // not: they span both sockets, but leave cores idle.
    if (alone < 2e5 * double(most))
        for (const unsigned threads : {12u, 8u, 6u, 4u, 3u, 2u, 16u, 24u, 32u, 48u})
            if (threads <= most / 2)
                consider(threads);
    return best;
}

// Estimating takes about a microsecond, a third of the time of the smallest products that
// use threads. Programs tend to multiply the same shape many times.
template <typename T>
ThreadGrid chooseGrid(size_t most, size_t M, size_t N, size_t K, bool transA = false, bool transB = false) {
    struct Call {
        size_t most, M, N, K;
        bool transA, transB;
        bool operator==(const Call &) const = default;
    };
    static thread_local Call last{};
    static thread_local ThreadGrid grid{1, 1};
    const Call call{most, M, N, K, transA, transB};
    if (!(call == last)) {
        grid = estimateGrid<T>(most > 1 ? std::min(most, coresAvailable()) : 1, M, N, K, transA, transB);
        last = call;
    }
    return grid;
}

// Whether threads share rows, see share.hpp. Products of less than some 40 us per thread are over
// before that pays off.
template <typename T> bool sharesRows(double M, double N, double K, double threads) {
    static const double ENOUGH = double(explore("GEMM_SHAREFROM", 100000));
    return M * N * K >= ENOUGH * PRODUCTS_PER_CYCLE<T> * threads;
}

// The threads of a product, in teams. Each team computes some columns of C, for all or a part
// of the inner indices, and shares the rows. All teams but those with the first inner indices
// add up copies of C.
template <typename T> class Teams {
    const Problem<T> &pr;
    const ThreadGrid grid;
    // Of the copies, one for each part of the inner indices but the first. Rows are an odd
    // number of cache lines apart, so that they do not collide in L1.
    const size_t skip, elements;
    T *const copies;
    const size_t lead;

    static T *memoryFor(size_t count) {
        static constinit thread_local Scratch scratch;
        return count ? scratch.get<T>(count) : nullptr;
    }
    size_t firstColumn(size_t part) const { return columnCut<T>(pr.N, part, grid.cols, lead); }
    size_t firstRow(size_t part) const { return pr.M * part / grid.rows; }

  public:
    // Columns [left, right) of a product.
    struct Work {
        Problem<T> pr;
        size_t left, right;
        bool any() const { return pr.K && left < right; }
    };

    Teams(const Problem<T> &problem, const ThreadGrid &threadGrid)
        : pr(problem), grid(threadGrid), skip((divUp(divUp(pr.N, COLUMN_UNIT<T>), grid.cols) | 1) * COLUMN_UNIT<T>),
          elements(roundUp(pr.M * skip, 4096 / sizeof(T))), copies(memoryFor((grid.depths - 1) * grid.cols * elements)),
          lead(leadToLines(pr, grid.cols)) {}

    size_t count() const { return grid.cols * grid.depths; }
    size_t members() const { return grid.rows; }
    size_t threads() const { return count() * members(); }
    size_t rows() const { return pr.M; }
    bool haveCopies() const { return grid.depths > 1; }
    // Threads next to each other share rows, and then columns.
    size_t teamOf(size_t thread) const { return thread / grid.rows; }
    size_t memberOf(size_t thread) const { return thread % grid.rows; }

    Work workOf(size_t team) const {
        const size_t depth = team / grid.cols, part = team % grid.cols;
        Work work{pr, firstColumn(part), firstColumn(part + 1)};
        work.pr.threads = threads();
        if (grid.depths == 1)
            return work;
        // Whole groups of 8, the most that any kernel takes at a time.
        const size_t groups = divUp(pr.K, 8), p0 = groups * depth / grid.depths * 8;
        work.pr.K = std::min(pr.K, groups * (depth + 1) / grid.depths * 8) - p0;
        work.pr.A = pr.a(0, p0);
        work.pr.B = pr.b(p0, work.left);
        work.pr.N = work.right - work.left;
        work.pr.C = depth ? copies + (team - grid.cols) * elements : pr.c(0, work.left);
        work.pr.ldc = depth ? skip : pr.ldc;
        return {work.pr, 0, work.pr.N};
    }

    // Adds the copies to C. The threads that computed the same tile of C share that.
    void addCopies(size_t team, size_t member) const {
        const size_t depth = team / grid.cols, part = team % grid.cols;
        const size_t i0 = firstRow(member), m = firstRow(member + 1) - i0;
        const size_t j0 = firstColumn(part), n = firstColumn(part + 1) - j0;
        const bool byRows = m >= grid.depths;
        const size_t first = byRows ? m * depth / grid.depths : 0;
        const size_t last = byRows ? m * (depth + 1) / grid.depths : m;
        const size_t left = byRows ? 0 : columnCut<T>(n, depth, grid.depths);
        const size_t right = byRows ? n : columnCut<T>(n, depth + 1, grid.depths);
        for (size_t i = i0 + first; i < i0 + last; ++i)
            for (size_t other = 1; other < grid.depths; ++other) {
                const T *from = copies + ((other - 1) * grid.cols + part) * elements + i * skip;
                T *to = pr.c(i, j0);
                for (size_t j = left; j < right; ++j)
                    to[j] = static_cast<T>(to[j] + from[j]);
            }
    }
};

} // namespace gemm_tuned
