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
#include "share.hpp"
#include "threads.hpp"

namespace gemm_tuned {

template <typename T> void tileAsStored(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    useAvx512() ? avx512::tileAsStored(pr, share, j0, j1) : avx2::tileAsStored(pr, share, j0, j1);
}

// Computes columns [j0, j1) of C on the calling thread, for the rows that share gives it.
template <typename T> void tile(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    static const size_t SWAP = explore("GEMM_SWAP", 1); // 0 is never, 2 is always
    const size_t i0 = share.firstRow(), i1 = share.lastRow(), M = i1 - i0, N = j1 - j0;
    const bool swap = SWAP == 1 ? (pr.transA || pr.transB) && pr.cheaperTransposed(M, N) : SWAP == 2;
    if (!swap || !share.keep())
        return tileAsStored(pr, share, j0, j1);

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
            RowShare all(0, n);
            tileAsStored(piece.transposed(result, skip), all, 0, m);
            useAvx512() ? avx512::transposeExactly(result, skip, n, m, pr.c(i, j), pr.ldc)
                        : avx2::transposeExactly(result, skip, n, m, pr.c(i, j), pr.ldc);
            pr.deliver(i, i + m, j, j + n);
        }
}

struct NoProbe {
    void operator()(int, bool) const {}
};

template <typename T> void clear(const Problem<T> &pr) {
    for (size_t i = 0; i < pr.M; ++i)
        std::fill_n(pr.c(i, 0), pr.N, T(0));
}

// Computes the whole of C on the calling thread.
template <typename T> void runAlone(const Problem<T> &pr) {
    RowShare all(0, pr.M);
    tile(pr, all, 0, pr.N);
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
        return runAlone(pr);
    const ThreadGrid grid = chooseGrid<T>(omp_get_max_threads(), pr.M, pr.N, pr.K);
    const Teams<T> teams(pr, grid);
    const size_t threads = teams.count() * grid.rows;
    if (threads == 1)
        return runAlone(pr);

    // Products of less than some 40 us per thread are over before that pays off.
    static const size_t ENOUGH = explore("GEMM_SHAREFROM", 100000);
    const bool sharing = double(pr.M) * pr.N * pr.K >= ENOUGH * PRODUCTS_PER_CYCLE<T> * double(threads);
    static constinit thread_local Scratch scratch;
    const size_t bytes = RowTeam::bytesFor(pr.M, grid.rows);
    char *state = sharing ? scratch.get<char>(teams.count() * bytes + APART) : nullptr;
    state += -reinterpret_cast<uintptr_t>(state) % APART;
    Counter openTeams;
    const auto rowsOf = [&](size_t team) { return RowTeam(pr.M, grid.rows, state + team * bytes, openTeams); };
    for (size_t team = 0; sharing && team < teams.count(); ++team)
        if (teams.workOf(team).any())
            rowsOf(team).start();

#pragma omp parallel num_threads(int(threads))
    {
        // OpenMP may grant fewer threads, a single one inside another parallel region.
        const auto forMyParts = [&](const auto &compute) {
            for (size_t t = omp_get_thread_num(); t < threads; t += omp_get_num_threads())
                compute(teams.teamOf(t), teams.memberOf(t));
        };
        const int me = omp_get_thread_num();
        probe(me, false);
        forMyParts([&](size_t team, size_t member) {
            const auto work = teams.workOf(team);
            RowTeam rows = rowsOf(team);
            RowShare share = sharing ? RowShare(rows, member)
                                     : RowShare(pr.M * member / grid.rows, pr.M * (member + 1) / grid.rows);
            if (!work.pr.K && member == 0)
                clear(work.pr);
            else if (work.any() && share.firstRow() < share.lastRow())
                tile(work.pr, share, work.left, work.right);
        });
        // Then help others, as long as there are rows that nobody has taken.
        size_t looks = 0;
        for (size_t x = teams.teamOf(me); sharing && openTeams.value.load(std::memory_order_acquire); ++x) {
            const size_t team = x % teams.count();
            const auto work = teams.workOf(team);
            RowTeam rows = rowsOf(team);
            if (work.any() && rows.isOpen()) {
                RowShare helper(rows, grid.rows);
                useAvx512() ? avx512::packedTile(work.pr, helper, work.left, work.right)
                            : avx2::packedTile(work.pr, helper, work.left, work.right);
            }
            waitABit(looks);
        }
        probe(me, true);
        if (grid.depths > 1) {
#pragma omp barrier
            forMyParts([&](size_t team, size_t member) { teams.addCopies(team, member); });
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
