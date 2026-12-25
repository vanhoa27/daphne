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

// Every thread computes its part of a product with compute(team, work, share). If they share
// rows, it then helps others with compute, as long as there are rows that nobody has taken.
// probe(thread, done) is called around the work of each thread, for explore/.
template <typename T, class Compute, class Probe>
void runTeams(const Teams<T> &teams, bool sharing, const Compute &compute, Probe probe) {
    const size_t threads = teams.threads(), M = teams.rows(), members = teams.members();
    static constinit thread_local Scratch scratch;
    const size_t bytes = RowTeam::bytesFor(M, members);
    char *state = sharing ? scratch.get<char>(teams.count() * bytes + APART) : nullptr;
    state += -reinterpret_cast<uintptr_t>(state) % APART;
    Counter openTeams;
    const auto rowsOf = [&](size_t team) { return RowTeam(M, members, state + team * bytes, openTeams); };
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
            RowShare share = sharing ? RowShare(rows, member) : RowShare(M * member / members, M * (member + 1) / members);
            if (!work.pr.K && member == 0)
                clear(work.pr);
            else if (work.any() && share.firstRow() < share.lastRow())
                compute(team, work, share);
        });
        size_t looks = 0;
        for (size_t x = teams.teamOf(me); sharing && openTeams.value.load(std::memory_order_acquire); ++x) {
            const size_t team = x % teams.count();
            const auto work = teams.workOf(team);
            RowTeam rows = rowsOf(team);
            if (work.any() && rows.isOpen()) {
                RowShare helper(rows, members);
                compute(team, work, helper);
            }
            waitABit(looks);
        }
        probe(me, true);
        if (teams.haveCopies()) {
#pragma omp barrier
            forMyParts([&](size_t team, size_t member) { teams.addCopies(team, member); });
        }
    }
}

// Strassen's algorithm with all threads together. Returns false if it does not pay off.
template <typename T, class Probe> bool runStrassen(const Problem<T> &pr, Probe probe) {
    const size_t most = std::min<size_t>(omp_get_max_threads(), coresAvailable());
    if (most == 1 || !useAvx512() || pr.transA || pr.transB || avx512::startsSmall(pr))
        return false;
    const avx512::StrassenPlan plan = avx512::planStrassen<T>(pr.M, pr.N, pr.K, most);
    if (!plan.levels)
        return false;
    const avx512::StrassenCut cut = avx512::strassenCut<T>(plan.levels, pr.M, pr.N, pr.K);
    const Problem<T> block{cut.m, cut.n, cut.k, pr.A, pr.lda, false, pr.B, pr.ldb, false, nullptr, 0};
    const Teams<T> teams(block, {plan.threadRows, plan.threadColumns});
    // Every team adds up its part of a product in memory of its own.
    size_t largest = 0;
    for (size_t team = 0; team < teams.count(); ++team)
        if (const auto work = teams.workOf(team); work.any())
            largest = std::max(largest, avx512::StrassenBlocking<T>(work.right - work.left, cut.k).skip * cut.m);
    static constinit thread_local Scratch scratch;
    T *const sums = scratch.get<T>(largest * teams.count());
    runTeams(
        teams, true,
        [&](size_t team, const auto &work, RowShare &share) {
            avx512::strassen(pr, cut, share, work.left, work.right, sums + team * largest, false);
        },
        probe);
    return true;
}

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
    if constexpr (std::is_integral_v<T>)
        if (runStrassen(pr, probe))
            return;
    const Teams<T> teams(pr, chooseGrid<T>(omp_get_max_threads(), pr.M, pr.N, pr.K));
    if (teams.threads() == 1)
        return runAlone(pr);

    // Products of less than some 40 us per thread are over before that pays off.
    static const size_t ENOUGH = explore("GEMM_SHAREFROM", 100000);
    const bool sharing = double(pr.M) * pr.N * pr.K >= ENOUGH * PRODUCTS_PER_CYCLE<T> * double(teams.threads());
    runTeams(
        teams, sharing,
        [](size_t, const auto &work, RowShare &share) {
            if (!share.helps())
                tile(work.pr, share, work.left, work.right);
            else if (useAvx512())
                avx512::packedTile(work.pr, share, work.left, work.right);
            else
                avx2::packedTile(work.pr, share, work.left, work.right);
        },
        probe);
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
