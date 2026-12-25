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

// How threads share the work: C is cut into rows x cols tiles, one per thread.
struct ThreadGrid {
    size_t rows, cols;
};

// Columns are cut between whole vectors, and for int8 between whole tiles, which
// always compute 64 columns. Cutting at cache-line borders of C instead, to rule
// out false sharing, is slower: those are off by a few columns, and the extra
// vector one thread gets is worth more than the shared lines.
template <typename T> constexpr size_t COLUMN_UNIT = CACHE_LINE / sizeof(T);

template <typename T> size_t columnCut(size_t N, size_t part, size_t parts) {
    return std::min(N, divUp(N, COLUMN_UNIT<T>) * part / parts * COLUMN_UNIT<T>);
}

// What the kernels reach with many threads, roughly.
template <typename T>
constexpr double PRODUCTS_PER_CYCLE = std::is_same_v<T, float>    ? 26
                                      : std::is_same_v<T, double> ? 13
                                      : sizeof(T) == 1            ? 58
                                      : sizeof(T) == 4            ? 12
                                                                  : 4.7;

// Chooses how many threads to use, at most so many, and their grid, by estimating
// the cycles each way takes. The constants are fitted to timing all grids of 1 to
// 24 threads for 5 types and squares of 48 to 5000.
template <typename T> ThreadGrid chooseGrid(size_t most, size_t M, size_t N, size_t K) {
    static const size_t ROWS = explore("GEMM_ROWS", 0), THREADS = explore("GEMM_THREADS", 0);
    if (THREADS || ROWS) {
        const size_t rows = ROWS ? ROWS : 1;
        return {rows, (THREADS ? THREADS : most) / rows};
    }
    // Starting threads, waiting for the last one, and getting the data to their
    // caches. The last term stands for the way to the second socket.
    static const double START = double(explore("GEMM_START", 100)) / 100;
    const auto overheadOf = [](double threads) { return START * (15000 + 1300 * threads + 28 * threads * threads); };

    // Per inner index, a thread computes its tile, has to wait for its columns of B
    // to be packed, and reads its rows of A in place, which counts less.
    constexpr double PER_B = sizeof(T) / 1.3;
    constexpr double ROWS_AT_ONCE = std::is_floating_point_v<T> || sizeof(T) == 1 ? 6 : 4;
    const bool cached = double(M) * double(K) * sizeof(T) < 3e6;
    const auto perA = [cached](double sharers) {
        if (cached)
            return 0.5 * sizeof(T);
        // Float kernels are so fast that memory limits them on 24 cores. Then it
        // counts that all threads in a row of the grid read the same rows of A at
        // about the same time, and get them from each other through L3.
        return std::is_floating_point_v<T> ? sizeof(T) * (0.04 + 0.11 / sharers) : PER_B / 3;
    };
    // All in floating point: a 64-bit integer division takes 40 cycles, and a small
    // product only a few thousand.
    const double units = std::ceil(double(N) / COLUMN_UNIT<T>);
    const auto cyclesOf = [&](double r, double c) {
        const double rows = std::ceil(std::ceil(double(M) / r) / ROWS_AT_ONCE) * ROWS_AT_ONCE;
        const double cols = std::ceil(units / c) * COLUMN_UNIT<T>;
        return double(K) * (rows * cols / PRODUCTS_PER_CYCLE<T> + cols * PER_B + rows * perA(c));
    };

    const double alone = cyclesOf(1, 1);
    if (alone <= overheadOf(2))
        return {1, 1};
    ThreadGrid best{1, 1};
    double least = alone;
    const auto consider = [&](unsigned threads) {
        const double overhead = overheadOf(threads);
        if (alone / threads + overhead >= least)
            return;
        for (unsigned r = 1; r <= threads; ++r) {
            if (threads % r)
                continue;
            const double cycles = cyclesOf(r, threads / r) + overhead;
            if (cycles < least) {
                least = cycles;
                best = {r, threads / r};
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

template <typename T> void tileAsStored(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    if (useAvx512()) {
        const size_t M = i1 - i0, N = j1 - j0;
        const bool narrow = !pr.transA && avx512::dotIsFaster<T>(N, pr.K);
        if (narrow ? avx512::directBeatsDots<T>(M, N, pr.K) : avx512::directIsFaster<T>(M, N, pr.K, pr.transB))
            return avx512::direct(pr, i0, i1, j0, j1);
        if (narrow)
            return avx512::fewColumns(pr, i0, i1, j0, j1);
    }
    if constexpr (std::is_floating_point_v<T>)
        useAvx512() ? avx512::fpDriver(pr, i0, i1, j0, j1) : avx2::fpDriver(pr, i0, i1, j0, j1);
    else if constexpr (sizeof(T) >= 4)
        useAvx512() ? avx512::integerTile(pr, i0, i1, j0, j1) : avx2::integerTile(pr, i0, i1, j0, j1);
    else
        useAvx512() ? avx512::int8Tile(pr, i0, i1, j0, j1) : avx2::int8Tile(pr, i0, i1, j0, j1);
}

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void tile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    static const size_t SWAP = explore("GEMM_SWAP", 1); // 0 is never, 2 is always
    Problem<T> part = pr;
    part.M = i1 - i0;
    part.N = j1 - j0;
    if (SWAP == 0 || (SWAP == 1 && !((pr.transA || pr.transB) && part.cheaperTransposed())))
        return tileAsStored(pr, i0, i1, j0, j1);

    // In pieces, because each needs memory for its transposed result.
    static thread_local Scratch scratch;
    static const size_t LARGEST = explore("GEMM_PIECE", 1024);
    const size_t rows = evenPart(part.M, LARGEST), cols = evenPart(part.N, LARGEST);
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

// probe(thread, done) is called around the work of each thread, for explore/.
template <typename T, class Probe = NoProbe> void runThreads(const Problem<T> &pr, Probe probe = {}) {
    if (pr.M == 0 || pr.N == 0)
        return;
    if (pr.K == 0) {
        for (size_t i = 0; i < pr.M; ++i)
            std::fill_n(pr.c(i, 0), pr.N, T(0));
        return;
    }
    // Too small for more threads. Even estimating that would take a while, compared
    // to a product of a few hundred cycles.
    static const size_t ALONE = explore("GEMM_ALONE", 1 << 16);
    if (pr.M * pr.N * pr.K <= ALONE)
        return tile(pr, 0, pr.M, 0, pr.N);
    const ThreadGrid grid = chooseGrid<T>(omp_get_max_threads(), pr.M, pr.N, pr.K);
    const size_t threads = grid.rows * grid.cols;
    if (threads == 1) {
        tile(pr, 0, pr.M, 0, pr.N);
        return;
    }
    Problem<T> shared = pr;
    shared.threads = threads;
#pragma omp parallel num_threads(int(threads))
    // OpenMP may grant fewer threads, a single one inside another parallel region.
    for (size_t t = omp_get_thread_num(); t < threads; t += omp_get_num_threads()) {
        const size_t r = t % grid.rows, c = t / grid.rows;
        const size_t i0 = pr.M * r / grid.rows, i1 = pr.M * (r + 1) / grid.rows;
        const size_t j0 = columnCut<T>(pr.N, c, grid.cols), j1 = columnCut<T>(pr.N, c + 1, grid.cols);
        probe(int(t), false);
        if (i0 < i1 && j0 < j1)
            tile(shared, i0, i1, j0, j1);
        probe(int(t), true);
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
