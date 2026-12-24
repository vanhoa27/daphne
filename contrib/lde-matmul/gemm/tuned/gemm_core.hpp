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

// Splits C into rows x cols tiles, one per thread. A thread copies its rows of
// A and its columns of B for itself, so the best grid has the least of both.
struct Grid {
    size_t rows, cols;
};

inline Grid chooseGrid(size_t threads, size_t M, size_t N) {
    Grid best{threads, 1};
    double bestCost = 1e300;
    for (size_t r = 1; r <= threads; ++r) {
        if (threads % r)
            continue;
        const size_t c = threads / r;
        const double cost = double(divUp(M, r)) + double(divUp(N, c));
        if (cost < bestCost) {
            bestCost = cost;
            best = {r, c};
        }
    }
    return best;
}

// 8-bit integers without AVX-512, until they get a kernel.
template <typename T> void naiveTile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    for (size_t i = i0; i < i1; ++i) {
        std::fill(pr.c(i, j0), pr.c(i, j1), T(0));
        for (size_t p = 0; p < pr.K; ++p)
            for (size_t j = j0; j < j1; ++j)
                *pr.c(i, j) = T(*pr.c(i, j) + *pr.a(i, p) * *pr.b(p, j));
    }
}

template <typename T> void tile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    if constexpr (std::is_floating_point_v<T>)
        useAvx512() ? avx512::fpTile(pr, i0, i1, j0, j1) : avx2::fpTile(pr, i0, i1, j0, j1);
    else if constexpr (sizeof(T) >= 4)
        useAvx512() ? avx512::winogradTile(pr, i0, i1, j0, j1) : avx2::winogradTile(pr, i0, i1, j0, j1);
    else
        useAvx512() ? avx512::int8Tile(pr, i0, i1, j0, j1) : naiveTile(pr, i0, i1, j0, j1);
}

template <typename T> void runThreads(const Problem<T> &pr) {
    if (pr.M == 0 || pr.N == 0)
        return;
    if (pr.K == 0) {
        for (size_t i = 0; i < pr.M; ++i)
            std::fill_n(pr.c(i, 0), pr.N, T(0));
        return;
    }
    // Below this many products per thread, starting the threads costs more
    // than they save.
    const double products = double(pr.M) * pr.N * pr.K;
    const size_t threads = std::max(1.0, std::min<double>(omp_get_max_threads(), products / 250000));
    if (threads == 1) {
        tile(pr, 0, pr.M, 0, pr.N);
        return;
    }
    const Grid grid = chooseGrid(threads, pr.M, pr.N);
#pragma omp parallel num_threads(int(threads))
    {
        const size_t t = omp_get_thread_num(), r = t % grid.rows, c = t / grid.rows;
        const size_t i0 = pr.M * r / grid.rows, i1 = pr.M * (r + 1) / grid.rows;
        const size_t j0 = pr.N * c / grid.cols, j1 = pr.N * (c + 1) / grid.cols;
        if (i0 < i1 && j0 < j1)
            tile(pr, i0, i1, j0, j1);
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
