#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <sched.h>
#include <type_traits>

#include "../memory/memory.hpp"
#include "../core/tuning.hpp"

namespace gemm_tuned {

// For threads that wait: whoever they wait for may need their core.
inline void waitABit(size_t &looks) { ++looks < 1000 ? _mm_pause() : void(sched_yield()); }

// What one thread writes and others do not, has to be this far apart. Not one cache line but
// two: the prefetcher of L2 always fetches the other one of a pair as well.
constexpr size_t APART = 2 * CACHE_LINE;

struct alignas(APART) Counter {
    std::atomic<uint32_t> value = 0;
};

// Shares the rows of C among the threads that compute the same columns, a team.
//
// All threads of a team pack the same blocks of B in the same order, each into its own
// cache. Such a block is a step. In every step a thread first computes its own rows, from
// the top. Then it takes some from the bottom of others, before it goes on to the next step.
// When it is done with all steps, it helps whoever is not, in its own team or another one.
//
// So a thread that starts late or runs slowly gets fewer rows, instead of keeping all others
// waiting. That happens in every call after a pause: idle cores take some 10 ms to reach
// their clock, each in its own way. With fixed parts, 24 threads were busy for only 70% of
// the time at 2048.
//
// If all threads are equally fast, none of this gains anything, and it must not cost much
// either. A small product takes 50 us, and one cache line that all threads want at the same
// time takes several. So threads mostly touch what is their own.
class RowTeam {
    // What is not given out yet of the rows of one thread, in chunks, for the step that was
    // opened last. That counts from 1, and 0 is before the first. Steps only increase, and
    // within one the range only shrinks, so no value ever returns.
    struct Left {
        uint32_t opened, begin, end;

        // A block has at most 65 chunks. Steps need the other bits: there are 15 million if all
        // sides are 100000.
        static constexpr unsigned BITS = 17;
        static constexpr uint64_t MASK = (uint64_t(1) << BITS) - 1;
        static Left from(uint64_t word) {
            return {uint32_t(word >> 2 * BITS), uint32_t(word >> BITS & MASK), uint32_t(word & MASK)};
        }
        uint64_t word() const { return uint64_t(opened) << 2 * BITS | uint64_t(begin) << BITS | end; }
        uint32_t count() const { return end - begin; }
    };
    // Instead of a step: the owner computes its rows in some other way.
    static constexpr uint32_t KEPT = (1u << (64 - 2 * Left::BITS)) - 1;

    struct alignas(APART) Part {
        std::atomic<uint64_t> left;
    };
    // How many steps are finished for a chunk. Each step adds to what the one before has
    // stored, maybe in another thread.
    using Finished = std::atomic<uint32_t>;

    size_t rows, members;
    // Teams with rows to give out, and parts of this team.
    Counter *openTeams, *openParts;
    Part *parts;
    Finished *finished;

    friend class RowShare;

    size_t firstRow(size_t member) const { return rows * member / members; }
    size_t mostRows() const { return divUp(rows, members); }

    // Somebody has to clear these, so there must not be too many. RowShare::plan keeps to it,
    // as long as blocks of rows have some 40 rows or more.
    static size_t countersPerPart(size_t rows, size_t members) {
        return roundUp(200 + divUp(rows, members) / 40, APART / sizeof(Finished));
    }
    size_t countersPerPart() const { return countersPerPart(rows, members); }

    void closePart() const {
        if (openParts->value.fetch_sub(1, std::memory_order_acq_rel) == 1)
            openTeams->value.fetch_sub(1, std::memory_order_acq_rel);
    }

  public:
    static size_t bytesFor(size_t rows, size_t members) {
        return sizeof(Counter) + members * (sizeof(Part) + countersPerPart(rows, members) * sizeof(Finished));
    }

    // The memory has to start at a multiple of APART. Every thread has its own object, since
    // the kernels read it all the time. A common one cost 8% for int32 at 1688x195x488.
    RowTeam(size_t rowCount, size_t memberCount, char *memory, Counter &teams)
        : rows(rowCount), members(memberCount), openTeams(&teams), openParts(reinterpret_cast<Counter *>(memory)),
          parts(reinterpret_cast<Part *>(openParts + 1)), finished(reinterpret_cast<Finished *>(parts + memberCount)) {}

    // For one thread, before the others come.
    void start() {
        openTeams->value.fetch_add(1, std::memory_order_relaxed);
        openParts->value.store(uint32_t(std::min(rows, members)), std::memory_order_relaxed);
        for (size_t who = 0; who < members; ++who)
            parts[who].left.store(0, std::memory_order_relaxed);
        std::fill_n(reinterpret_cast<uint32_t *>(finished), members * countersPerPart(), 0);
    }

    bool isOpen() const { return openParts->value.load(std::memory_order_acquire); }
};

// Rows of the tile, or of the whole matrix for a team.
struct Rows {
    size_t begin = 0, end = 0;
    // Of so many chunks, if anybody waits for them to be finished.
    std::atomic<uint32_t> *finished = nullptr;
    size_t chunks = 0;

    size_t count() const { return end - begin; }
    explicit operator bool() const { return begin < end; }
};

// Where one thread gets its rows from. Without a team, it gets all of them at once in every
// step, and none of this costs anything.
class RowShare {
    using Left = RowTeam::Left;
    friend class CopiedRows;

    RowTeam *team = nullptr;
    size_t member = 0, first, last;
    // Rows are cut into blocks. Each goes through all its steps before the next one starts.
    size_t blockRows = 0, stepsPerBlock = 1, chunk = 0, chunksPerBlock = 0;
    // For the lone thread the step whose rows it has got, for a helper the first with work.
    size_t given = SIZE_MAX, start = 0;

    std::atomic<uint64_t> &wordOf(size_t who) const { return team->parts[who].left; }

    Rows blockOf(size_t who, size_t step) const {
        const size_t begin = team->firstRow(who) + step / stepsPerBlock * blockRows, end = team->firstRow(who + 1);
        return {std::min(begin, end), std::min(begin + blockRows, end)};
    }

    // A few more rows in the last chunk are better than one of its own for them.
    size_t chunksIn(const Rows &rows) const { return rows ? std::max(rows.count() / chunk, size_t(1)) : 0; }

    Left leftOf(size_t who) const { return Left::from(wordOf(who).load(std::memory_order_acquire)); }

    // How many chunks others may take. Those of a thread that did not start yet are all free,
    // but nobody takes the last one of a thread at work.
    size_t spareIn(size_t who, size_t step) const {
        const Left left = leftOf(who);
        if (left.opened == step && !left.count())
            return chunksIn(blockOf(who, step));
        const bool started = left.begin > 0;
        return left.opened == step + 1 && left.count() ? left.count() - started : 0;
    }

    // Whether these rows are still in an earlier step. The last block may have none.
    bool isBehind(size_t who, size_t step) const {
        const Left left = leftOf(who);
        return (left.opened < step || (left.opened == step && left.count())) && blockOf(who, step);
    }

    // A helper has nothing else to do, so it waits for threads that are not in this step
    // yet. Returns whether there are any. It does not look too often, because that slows
    // them down.
    bool waitForOthers(size_t step, size_t &looks) const {
        bool behind = false;
        for (size_t who = 0; who < team->members; ++who)
            behind |= isBehind(who, step);
        for (int i = 0; behind && i < 16; ++i)
            waitABit(looks);
        return behind;
    }

    // Whoever comes first opens the step, as soon as everything of the one before is given
    // out.
    //
    // This takes a microsecond or more while lines of C are on their way, because an atomic
    // operation waits until all stores are done. So a thread takes several of its own chunks
    // at first, a sixth of what is left. The others can still make up for it if it is slow.
    Rows takeFrom(size_t who, size_t step) {
        std::atomic<uint64_t> &word = wordOf(who);
        uint64_t seen = word.load(std::memory_order_acquire);
        for (;;) {
            Left left = Left::from(seen);
            if (left.opened == step && !left.count())
                left = {uint32_t(step + 1), 0, uint32_t(chunksIn(blockOf(who, step)))};
            if (left.opened != step + 1 || !left.count())
                return {};
            const bool own = who == member;
            const uint32_t taken = own ? divUp(left.count(), 6) : 1;
            const uint32_t index = own ? left.begin : left.end - taken;
            (own ? left.begin : left.end) = own ? index + taken : index;
            if (word.compare_exchange_weak(seen, left.word(), std::memory_order_acq_rel)) {
                if (!left.count() && !blockOf(who, step + 1))
                    team->closePart();
                return open(who, step, index, taken);
            }
        }
    }

    // The rows of chunks that belong to this thread now, once the steps before are finished
    // for them.
    Rows open(size_t who, size_t step, size_t index, size_t taken) const {
        const Rows all = blockOf(who, step);
        const size_t begin = all.begin + index * chunk;
        const size_t end = index + taken == chunksIn(all) ? all.end : begin + taken * chunk;
        if (stepsPerBlock == 1)
            return {begin, end};
        const size_t inBlock = step % stepsPerBlock;
        std::atomic<uint32_t> *finished =
            team->finished + team->countersPerPart() * who + step / stepsPerBlock * chunksPerBlock + index;
        // There is rarely anything to wait for, but whoever computes them may be suspended.
        for (size_t x = 0, looks = 0; inBlock && x < taken; ++x)
            while (finished[x].load(std::memory_order_acquire) != inBlock)
                waitABit(looks);
        return {begin, end, inBlock + 1 < stepsPerBlock ? finished : nullptr, taken};
    }

  public:
    // Rows that belong to this thread alone.
    RowShare(size_t firstRow, size_t lastRow) : first(firstRow), last(lastRow) {}
    // Those of a member of a team, or of a helper if there is no such member.
    RowShare(RowTeam &itsTeam, size_t itsMember)
        : team(&itsTeam), member(itsMember), first(itsMember < itsTeam.members ? itsTeam.firstRow(itsMember) : 0),
          last(itsMember < itsTeam.members ? itsTeam.firstRow(itsMember + 1) : 0) {}

    bool shared() const { return team; }
    bool helps() const { return team && member == team->members; }
    // Where to start with n things that all threads of a team have to load. Then each loads a part
    // of them from memory, and finds the rest in the caches of the others.
    size_t startOf(size_t n) const { return team && !helps() ? n * member / team->members : 0; }
    size_t firstRow() const { return first; }
    size_t lastRow() const { return last; }
    bool owns(const Rows &rows) const { return rows.begin >= first && rows.end <= last; }

    // The most rows that any thread of the team starts with. All of them have to cut the
    // product into the same blocks, so nothing about those may depend on the own rows.
    size_t mostRows() const { return team ? team->mostRows() : last - first; }

    // How many rows to base a choice on between packing B, for which threads share rows, and any
    // other way, for which they do not. Ways differ in how they round. So for floats, all threads
    // of a team and their helpers have to choose the same, or the result would depend on who
    // comes first. Integers are exact, there each thread may choose for its own rows, and helpers
    // take what the late ones leave.
    template <typename T> size_t rowsForChoice() const {
        return std::is_floating_point_v<T> ? mostRows() : last - first;
    }
    // Whether the calling thread helps where threads do not share rows, so that there is nothing to
    // do for it.
    template <typename T> bool helpsInVain() const { return std::is_floating_point_v<T> && helps(); }

    // For computing the own rows in some other way than others would. Fails if somebody has taken
    // some already, which happens only with integers.
    bool keep() {
        uint64_t untouched = 0;
        if (!team || helps())
            return true;
        if (!wordOf(member).compare_exchange_strong(untouched, Left{RowTeam::KEPT, 0, 0}.word(),
                                                    std::memory_order_acq_rel))
            return false;
        team->closePart();
        return true;
    }

    // All threads of a team have to call this with the same numbers, before the first step.
    // A row takes up to so many products per step. Chunks are multiples of unit rows.
    template <typename T> void plan(size_t rowsPerBlock, size_t steps, size_t products, size_t unit) {
        blockRows = rowsPerBlock;
        stepsPerBlock = steps;
        // Small enough to balance the threads at the end, but some 20 us at least, which is
        // long compared to what it takes to get one.
        static const size_t CYCLES = explore("GEMM_CHUNKWORK", 50000);
        const size_t enough = size_t(CYCLES * PRODUCTS_PER_CYCLE<T> / double(products)) + 1;
        const size_t wanted = std::clamp(enough, std::min(blockRows / 12, size_t(48)), size_t(48));
        chunk = roundUp(std::max(wanted, blockRows / 64), unit);
        chunksPerBlock = std::max(blockRows / chunk, size_t(1));
        if (!team)
            return;
        while (divUp(mostRows(), blockRows) * chunksPerBlock > team->countersPerPart() && chunksPerBlock > 1) {
            chunk *= 2;
            chunksPerBlock = std::max(blockRows / chunk, size_t(1));
        }
        if (helps()) {
            start = SIZE_MAX;
            for (size_t who = 0; who < team->members; ++who)
                start = std::min(start, size_t(std::max(leftOf(who).opened, 1u) - 1));
        }
    }

    // The next rows to compute in this step, or none.
    Rows take(size_t step) {
        if (!team) {
            if (given == step)
                return {};
            given = step;
            const size_t begin = first + step / stepsPerBlock * blockRows;
            return {begin, std::min(begin + blockRows, last)};
        }
        if (!helps())
            if (const Rows own = takeFrom(member, step))
                return own;
        // A member asks two others. A helper asks all, it knows that somebody has work.
        const size_t asked = helps() ? team->members : std::min(team->members - 1, size_t(2));
        for (;;) {
            size_t most = 0, whose = 0;
            for (size_t x = 1; x <= asked; ++x) {
                const size_t who = (member + x) % team->members;
                if (const size_t spare = spareIn(who, step); spare > most) {
                    most = spare;
                    whose = who;
                }
            }
            if (!most)
                return {};
            if (const Rows others = takeFrom(whose, step))
                return others;
        }
    }

    // Whether to pack a block of B at all: for own rows, or if there are enough others.
    bool worthPacking(size_t step) const {
        if (!team)
            return true;
        if (!helps()) {
            const Left left = leftOf(member);
            return left.opened <= step ? bool(blockOf(member, step)) : left.opened == step + 1 && left.count();
        }
        if (step < start)
            return false;
        size_t looks = 0;
        do {
            size_t spare = 0;
            for (size_t who = 0; who < team->members; ++who)
                spare += spareIn(who, step);
            // Packing takes about as long as computing 50 rows.
            if (spare * chunk >= 100)
                return true;
        } while (waitForOthers(step, looks));
        return false;
    }

    // Has to follow the computation of all rows that take() returns.
    void finish(const Rows &rows) const {
        // Nobody else changes these until then.
        for (size_t x = 0; rows.finished && x < rows.chunks; ++x)
            rows.finished[x].store(rows.finished[x].load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }
};

// Compact copies of rows of A, for the inner indices of one block of B. The own rows of a
// thread are copied when it first computes them, and serve for all blocks of B with the same
// inner indices. Rows from other threads are copied each time.
class CopiedRows {
    Scratch memory, marks;
    char *copies = nullptr;
    // For what each chunk of the own rows was copied last, counted from 1.
    uint32_t *copiedFor = nullptr;
    size_t rowSkip = 0;

  public:
    // To be called after plan().
    template <typename T> void begin(const RowShare &share, size_t skip) {
        rowSkip = skip;
        // Behind the own rows there is room for a chunk of others.
        const size_t others = share.team ? 2 * share.chunk : 0;
        copies = reinterpret_cast<char *>(memory.get<T>((share.blockRows + others) * skip));
        copiedFor = marks.get<uint32_t>(share.chunksPerBlock);
        std::fill_n(copiedFor, share.chunksPerBlock, 0);
    }

    size_t skip() const { return rowSkip; }

    // Calls copy(first row, number of rows, where to) for whatever is missing. Which of all
    // blocks of inner indices this is, over all steps, tells the copies apart.
    template <typename T, class Copy>
    const T *get(const RowShare &share, const Rows &rows, size_t innerBlock, const Copy &copy) {
        T *const all = reinterpret_cast<T *>(copies);
        if (!share.owns(rows)) {
            T *const others = all + share.blockRows * rowSkip;
            copy(rows.begin, rows.count(), others);
            return others;
        }
        const size_t row = (rows.begin - share.first) % share.blockRows,
                     chunk = share.team ? share.chunk : rows.count();
        for (size_t x = 0; x < rows.count();) {
            const size_t left = rows.count() - x, count = left < 2 * chunk ? left : chunk;
            uint32_t &mark = copiedFor[(row + x) / chunk];
            if (mark != innerBlock + 1)
                copy(rows.begin + x, count, all + (row + x) * rowSkip);
            mark = uint32_t(innerBlock + 1);
            x += count;
        }
        return all + row * rowSkip;
    }
};

} // namespace gemm_tuned
