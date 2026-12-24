#pragma once

#include <algorithm>
#include <cstddef>
#include <immintrin.h>

#include "memory.hpp"
#include "tuning.hpp"

namespace gemm_tuned {

// Cache lines the kernels fetch into L2 while they compute, so that the next rows
// of A and C are there when their turn comes. The hardware prefetcher cannot do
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
    size_t count = 0, used = 0, capacity = 0;
    // Strassen's algorithm adds the most: up to four blocks each of A, B and C.
    static constexpr size_t MOST_PARTS = 12;
    Part parts[MOST_PARTS];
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
        lines = scratch.get<const char *>(longestTake);
        if (!active)
            std::fill_n(lines, longestTake, harmless);
    }

    // Empties the queue and makes room for that many lines, and for take() to
    // return up to longestTake.
    void restart(size_t lineCount, size_t longestTake) {
        if (!active)
            return;
        if (lineCount != capacity) {
            capacity = lineCount;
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
        rows = std::min(rows, (capacity - count) / perRow);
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

} // namespace gemm_tuned
