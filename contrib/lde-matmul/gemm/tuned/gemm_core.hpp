#pragma once

// The kernel on raw storage. Knows nothing of DAPHNE, so that the programs in
// explore/ can build it alone.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <omp.h>
#include <type_traits>

#include "avx2.hpp"
#include "avx512.hpp"
#include "isa.hpp"
#include "problem.hpp"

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

// Products per cycle that the kernels reach.
template <typename T>
constexpr double PRODUCTS_PER_CYCLE = std::is_same_v<T, float>    ? 28.2
                                      : std::is_same_v<T, double> ? 13.9
                                      : sizeof(T) == 1            ? 58.5
                                      : sizeof(T) == 4            ? 12.8
                                                                  : 5.24;

// Chooses how many threads to use, at most so many, and how, by estimating the cycles
// each way takes: the arithmetic, and a cost per byte that a thread has to load.
//
// The constants are the same for all types, but one pair. They are fitted to 27000 timings:
// 230 random shapes of 3e5 to 1.5e10 products and squares of 64 to 4096, each divided in 16
// to 30 ways among up to 24 threads. The choice reaches 97% of the best way for small shapes
// of floats, 93% of doubles, and 94 to 98% for the others, on average.
template <typename T> ThreadGrid estimateGrid(size_t most, size_t M, size_t N, size_t K) {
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
        const double perA = 0.05 + far * (0.16 + 3.4 / c);
        // A small part of B stays in L2 from one call to the next, or needs no packing.
        // Nothing is computed while B is packed, which hurts the fast float kernels most.
        const bool smallB = cols * depth * BYTES <= 250 << 10;
        const double perB = (std::is_floating_point_v<T> ? (smallB ? 0.014 : 0.26) : (smallB ? 0.13 : 0.18)) + far * 3.7 / r;
        // C is loaded again for every further block of inner indices. Then copies are added.
        const double perC = 0.09 + 0.4 * std::max(0.0, depth / 384 - 1) + (d > 1 ? 1.4 : 0);
        // The hardware prefetcher runs past the end of a row into the columns of the next
        // thread, which then has to fetch its own lines of C back before it can write them.
        const double borders = c > 1 ? rows * (125 + 27 * vectors) : 0;
        const double narrow = vectors == 1 ? 1.15 : vectors == 2 ? 1.04 : 1;
        return rows * cols * depth / PRODUCTS_PER_CYCLE<T> * narrow + borders +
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
template <typename T> ThreadGrid chooseGrid(size_t most, size_t M, size_t N, size_t K) {
    struct Choice {
        size_t most, M, N, K;
        ThreadGrid grid;
    };
    static thread_local Choice last{0, 0, 0, 0, {1, 1}};
    if (last.most != most || last.M != M || last.N != N || last.K != K)
        last = {most, M, N, K, estimateGrid<T>(most, M, N, K)};
    return last.grid;
}

template <typename T> void tileAsStored(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    useAvx512() ? avx512::tileAsStored(pr, i0, i1, j0, j1) : avx2::tileAsStored(pr, i0, i1, j0, j1);
}

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void tile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    static const size_t SWAP = explore("GEMM_SWAP", 1); // 0 is never, 2 is always
    const size_t M = i1 - i0, N = j1 - j0;
    const bool swap = SWAP == 1 ? (pr.transA || pr.transB) && pr.cheaperTransposed(M, N) : SWAP == 2;
    if (!swap)
        return tileAsStored(pr, i0, i1, j0, j1);

    // In pieces, because each needs memory for its transposed result.
    static constinit thread_local Scratch scratch;
    static const size_t LARGEST = explore("GEMM_PIECE", 1024);
    const size_t rows = evenPart(M, LARGEST), cols = evenPart(N, LARGEST);
    const size_t skip = avx512::rowSkipFor<T>(rows);
    T *result = scratch.get<T>(cols * skip);
    for (size_t j = j0; j < j1; j += cols)
        for (size_t i = i0; i < i1; i += rows) {
            const size_t m = std::min(rows, i1 - i), n = std::min(cols, j1 - j);
            Problem<T> piece = pr;
            piece.M = m;
            piece.N = n;
            piece.A = pr.a(i, 0);
            piece.B = pr.b(0, j);
            tileAsStored(piece.transposed(result, skip), 0, n, 0, m);
            useAvx512() ? avx512::transposeExactly(result, skip, n, m, pr.c(i, j), pr.ldc)
                        : avx2::transposeExactly(result, skip, n, m, pr.c(i, j), pr.ldc);
        }
}

struct NoProbe {
    void operator()(int, bool) const {}
};

template <typename T> void clear(const Problem<T> &pr) {
    for (size_t i = 0; i < pr.M; ++i)
        std::fill_n(pr.c(i, 0), pr.N, T(0));
}

// probe(thread, done) is called around the work of each thread, for explore/.
template <typename T, class Probe = NoProbe> void runThreads(const Problem<T> &pr, Probe probe = {}) {
    if (pr.M == 0 || pr.N == 0)
        return;
    if (pr.K == 0)
        return clear(pr);
    // Too small for more threads. Even estimating that would take a while, compared
    // to a product of a few hundred cycles.
    static const size_t ALONE = explore("GEMM_ALONE", 1 << 16);
    if (pr.M * pr.N * pr.K <= ALONE)
        return tile(pr, 0, pr.M, 0, pr.N);
    const ThreadGrid grid = chooseGrid<T>(omp_get_max_threads(), pr.M, pr.N, pr.K);
    const size_t tiles = grid.rows * grid.cols, threads = tiles * grid.depths;
    if (threads == 1)
        return tile(pr, 0, pr.M, 0, pr.N);
    Problem<T> shared = pr;
    shared.threads = threads;
    const size_t lead = leadToLines(pr, grid.cols);

    // The copies of all tiles, one depth after the other.
    static constinit thread_local Scratch scratch;
    const size_t skip = avx512::rowSkipFor<T>(divUp(divUp(pr.N, COLUMN_UNIT<T>), grid.cols) * COLUMN_UNIT<T>);
    const size_t copySize = roundUp(divUp(pr.M, grid.rows) * skip, 4096 / sizeof(T));
    T *const copies = grid.depths > 1 ? scratch.get<T>((grid.depths - 1) * tiles * copySize) : nullptr;
    const auto copyOf = [&](size_t depth, size_t t) { return copies + ((depth - 1) * tiles + t % tiles) * copySize; };

#pragma omp parallel num_threads(int(threads))
    {
        // OpenMP may grant fewer threads, a single one inside another parallel region.
        const auto forEachPart = [&](const auto &work) {
            for (size_t t = omp_get_thread_num(); t < threads; t += omp_get_num_threads()) {
                const size_t depth = t / tiles, r = t % tiles % grid.rows, c = t % tiles / grid.rows;
                const size_t i0 = pr.M * r / grid.rows, i1 = pr.M * (r + 1) / grid.rows;
                const size_t j0 = columnCut<T>(pr.N, c, grid.cols, lead);
                const size_t j1 = columnCut<T>(pr.N, c + 1, grid.cols, lead);
                if (i0 < i1 && j0 < j1)
                    work(t, depth, i0, i1, j0, j1);
            }
        };
        forEachPart([&](size_t t, size_t depth, size_t i0, size_t i1, size_t j0, size_t j1) {
            probe(int(t), false);
            if (grid.depths == 1)
                tile(shared, i0, i1, j0, j1);
            else {
                Problem<T> part = shared;
                // Whole groups of 8, the most that any kernel takes at a time.
                const size_t groups = divUp(pr.K, 8), p0 = groups * depth / grid.depths * 8;
                part.K = std::min(pr.K, groups * (depth + 1) / grid.depths * 8) - p0;
                part.M = i1 - i0;
                part.N = j1 - j0;
                part.A = pr.a(i0, p0);
                part.B = pr.b(p0, j0);
                part.C = depth ? copyOf(depth, t) : pr.c(i0, j0);
                part.ldc = depth ? skip : pr.ldc;
                if (part.K)
                    tile(part, 0, part.M, 0, part.N);
                else
                    clear(part);
            }
            probe(int(t), true);
        });
        if (grid.depths > 1) {
#pragma omp barrier
            // The threads of a tile share the work of adding up its copies.
            forEachPart([&](size_t t, size_t depth, size_t i0, size_t i1, size_t j0, size_t j1) {
                const size_t m = i1 - i0, n = j1 - j0;
                const bool byRows = m >= grid.depths;
                const size_t first = byRows ? m * depth / grid.depths : 0;
                const size_t last = byRows ? m * (depth + 1) / grid.depths : m;
                const size_t left = byRows ? 0 : columnCut<T>(n, depth, grid.depths);
                const size_t right = byRows ? n : columnCut<T>(n, depth + 1, grid.depths);
                for (size_t i = first; i < last; ++i)
                    for (size_t other = 1; other < grid.depths; ++other) {
                        const T *from = copyOf(other, t) + i * skip;
                        T *to = pr.c(i0 + i, j0);
                        for (size_t j = left; j < right; ++j)
                            to[j] = static_cast<T>(to[j] + from[j]);
                    }
            });
        }
    }
}

template <typename T> void run(const Problem<T> &pr) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        // The low half of a product does not depend on the sign, and overflow
        // is only defined for unsigned types.
        using U = std::make_unsigned_t<T>;
        runThreads(Problem<U>{pr.M, pr.N, pr.K, reinterpret_cast<const U *>(pr.A), pr.lda, pr.transA,
                              reinterpret_cast<const U *>(pr.B), pr.ldb, pr.transB, reinterpret_cast<U *>(pr.C),
                              pr.ldc});
    } else {
        runThreads(pr);
    }
}

} // namespace gemm_tuned
