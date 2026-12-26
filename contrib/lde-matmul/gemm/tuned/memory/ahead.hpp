#pragma once

#include <algorithm>
#include <cstddef>
#include <immintrin.h>

#include "memory.hpp"
#include "../core/tuning.hpp"

namespace gemm_tuned {

// Cache lines the integer kernels fetch into L2 while they compute, so that the next
// rows of A and C are there when their turn comes. The hardware prefetcher cannot do
// that: it stops at every 4 KiB border and only starts after a few misses.
//
// A kernel call takes a fixed number of lines and prefetches one every few steps.
// All at once they would occupy the L1 fill buffers, which the kernel needs to
// load B. A list of addresses costs a kernel two loads per line, but no
// arithmetic, which would compete with the multiplications for ports.
class LineQueue {
    // Consecutive entries that belong to one call of addRows.
    struct Part {
        const char *first;
        size_t strideBytes, rows, rowBytes, begin;

        bool sameShape(const Part &other) const {
            return strideBytes == other.strideBytes && rows == other.rows && rowBytes == other.rowBytes &&
                   begin == other.begin;
        }
    };

    Scratch scratch;
    const char **lines = nullptr;
    const char *harmless = nullptr;
    // Room for capacity lines of parts, and after them for a take of up to longest.
    size_t count = 0, used = 0, capacity = 0, longest = 0;
    // Strassen's algorithm adds the most: up to four blocks each of A and C, and a sum.
    static constexpr size_t MOST_PARTS = 9;
    Part parts[MOST_PARTS] = {};
    // Parts added since restart, and those that lines still holds from before.
    size_t added = 0, known = 0;
    // Entries of harmless at the end, the first of which is number paddedFrom.
    size_t padding = 0, paddedFrom = 0;
    bool active = true;

    void forget() { known = padding = 0; }

  public:
    // Call this once per block of work, before anything else. If all operands
    // together have only so many bytes, they are in L2 anyway. Then the queue
    // stays empty, because filling it costs up to 20% of the time of a tiny
    // product. Kernels still get their lines, all of them harmless.
    void begin(size_t operandBytes, const void *anyAddress, size_t longestTake) {
        static const size_t CACHED = explore("GEMM_CACHED", 512 << 10);
        active = operandBytes > CACHED;
        harmless = static_cast<const char *>(anyAddress);
        forget();
        capacity = count = used = 0;
        longest = longestTake;
        lines = scratch.get<const char *>(longestTake);
        if (!active)
            std::fill_n(lines, longestTake, harmless);
    }

    // Empties the queue and makes room for that many lines, and for take() to
    // return up to longestTake.
    void restart(size_t lineCount, size_t longestTake) {
        if (!active)
            return;
        if (lineCount != capacity || longestTake > longest) {
            capacity = lineCount;
            longest = longestTake;
            lines = scratch.get<const char *>(lineCount + longestTake);
            forget();
        }
        count = used = added = 0;
    }

    void addRows(const void *first, size_t strideBytes, size_t rows, size_t rowBytes) {
        if (!active || added == MOST_PARTS)
            return;
        // One more than fits: rows rarely start at a line.
        const size_t perRow = rowBytes / CACHE_LINE + 1;
        rows = std::min(rows, divide(capacity - count, perRow));
        const Part part{static_cast<const char *>(first), strideBytes, rows, rowBytes, count};
        const char **entries = lines + count;
        // From one row of tiles to the next, a part only moves. Adding a constant
        // to its entries takes a tenth of the time of computing them.
        if (added < known && part.sameShape(parts[added])) {
            const ptrdiff_t distance = part.first - parts[added].first;
            for (size_t l = 0; l < rows * perRow; ++l)
                entries[l] += distance;
        } else {
            for (size_t r = 0; r < rows; ++r)
                for (size_t l = 0; l < perRow; ++l)
                    entries[r * perRow + l] = part.first + r * strideBytes + l * CACHE_LINE;
            known = added + 1;
            padding = 0;
        }
        parts[added++] = part;
        count += rows * perRow;
    }

    // Must follow the last addRows. Kernels take a fixed number of lines, so the
    // list goes on with one that does no harm.
    void finish(size_t longestTake) {
        if (!active || (padding >= longestTake && paddedFrom == count))
            return;
        std::fill_n(lines + count, longestTake, harmless);
        padding = longestTake;
        paddedFrom = count;
        known = added;
    }

    const char *const *take(size_t n) {
        const char *const *next = lines + used;
        used = std::min(used + n, count);
        return next;
    }
};

[[gnu::always_inline]] inline void fetchLine(const char *line) { _mm_prefetch(line, _MM_HINT_T1); }

// The lines that one kernel call prefetches, in this order: base + offsets[l].
struct Lines {
    const ptrdiff_t *offsets;
    const char *base;
};

// The same for the float kernels. They load so much from L2 that it matters when
// lines are fetched: one on its way occupies one of 12 L1 fill buffers, for up to
// 270 cycles. So the lines are spread evenly over a row of tiles, its first tiles
// fetch rows of A, the others rows of C.
//
// From one row of tiles to the next, only the two bases move. Updating a list of
// addresses this long would cost 3% of the time.
class RowsAhead {
  public:
    struct Part {
        size_t strideBytes, rows, rowBytes;
        bool operator==(const Part &) const = default;
        // One more than fits: rows rarely start at a line.
        size_t perRow() const { return rowBytes / CACHE_LINE + 1; }
        size_t lines() const { return rows * perRow(); }
    };

  private:
    Scratch scratch;
    ptrdiff_t *offsets = nullptr;
    Part a{}, c{};
    size_t calls = 0, perCall = 0, callsForA = 0, call = 0;
    const char *baseA = nullptr, *baseC = nullptr;
    bool active = false;

    // Slots without a line of their own fetch the first one again, which is free.
    static void spread(const Part &part, ptrdiff_t *slots, size_t slotCount) {
        std::fill_n(slots, slotCount, 0);
        const size_t perRow = part.perRow();
        // Slots per line, with 32 fractional bits.
        const size_t step = std::max((slotCount << 32) / part.lines(), size_t(1) << 32);
        for (size_t r = 0, at = 0; r < part.rows; ++r)
            for (size_t x = 0; x < perRow && at >> 32 < slotCount; ++x, at += step)
                slots[at >> 32] = r * part.strideBytes + x * CACHE_LINE;
    }

  public:
    // A row of tiles is calls kernel calls, and each takes perCall lines. If nothing
    // is useful because all operands are in L2 anyway, the kernels still get lines,
    // but always the same one.
    void plan(bool useful, size_t newCalls, size_t newPerCall, const Part &newA, const Part &newC) {
        if (active == useful && calls == newCalls && perCall == newPerCall && a == newA && c == newC)
            return;
        active = useful, calls = newCalls, perCall = newPerCall, a = newA, c = newC;
        offsets = scratch.get<ptrdiff_t>(active ? calls * perCall : perCall);
        if (!active) {
            std::fill_n(offsets, perCall, 0);
            return;
        }
        const size_t both = a.lines() + c.lines();
        callsForA = std::clamp(divide(calls * a.lines() + both / 2, both), size_t(1), std::max(calls - 1, size_t(1)));
        // With few columns, C has so few lines that a call would be wasted on them.
        // They are fetched all at once.
        if (callsForA * perCall < a.lines() && 4 * c.lines() < a.lines())
            callsForA = calls;
        spread(a, offsets, callsForA * perCall);
        spread(c, offsets + callsForA * perCall, (calls - callsForA) * perCall);
    }

    // Where the rows start that the coming row of tiles fetches.
    void next(const void *nextA, const void *nextC) {
        baseA = static_cast<const char *>(nextA);
        baseC = static_cast<const char *>(nextC);
        call = 0;
        if (active && callsForA == calls)
            for (size_t r = 0; r < c.rows; ++r)
                for (size_t x = 0; x < c.perRow(); ++x)
                    fetchLine(baseC + r * c.strideBytes + x * CACHE_LINE);
    }

    Lines take() {
        if (!active)
            return {offsets, baseA};
        const size_t now = call++;
        return {offsets + now * perCall, now < callsForA ? baseA : baseC};
    }
};

} // namespace gemm_tuned
