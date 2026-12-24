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
    Scratch scratch;
    const char **lines = nullptr;
    size_t count = 0, used = 0, capacity = 0;
    bool active = true;

  public:
    // Call this once per block of work, before anything else. If all operands
    // together have only so many bytes, they are in L2 anyway. Then the queue
    // stays empty, because filling it costs up to 20% of the time of a tiny
    // product. Kernels still get their lines, all of them harmless.
    void begin(size_t operandBytes, const void *harmless, size_t longestTake) {
        static const size_t CACHED = explore("GEMM_CACHED", 512 << 10);
        active = operandBytes > CACHED;
        if (!active) {
            capacity = count = used = 0;
            lines = scratch.get<const char *>(longestTake);
            std::fill_n(lines, longestTake, static_cast<const char *>(harmless));
        }
    }

    // Empties the queue and makes room for that many lines, and for take() to
    // return up to longestTake.
    void restart(size_t lineCount, size_t longestTake) {
        if (!active)
            return;
        capacity = lineCount;
        lines = scratch.get<const char *>(lineCount + longestTake);
        count = used = 0;
    }

    void addRows(const void *first, size_t strideBytes, size_t rows, size_t rowBytes) {
        if (!active)
            return;
        const char *row = static_cast<const char *>(first);
        // One more than fits: rows rarely start at a line.
        const size_t perRow = rowBytes / CACHE_LINE + 1;
        for (size_t r = 0; r < rows && count + perRow <= capacity; ++r, row += strideBytes, count += perRow)
            for (size_t l = 0; l < perRow; ++l)
                lines[count + l] = row + l * CACHE_LINE;
    }

    // Must follow the last addRows. Kernels take a fixed number of lines, so the
    // list goes on with one that does no harm.
    void finish(const void *harmless, size_t longestTake) {
        if (active)
            std::fill_n(lines + count, longestTake, static_cast<const char *>(harmless));
    }

    const char *const *take(size_t n) {
        const char *const *next = lines + used;
        used = std::min(used + n, count);
        return next;
    }
};

[[gnu::always_inline]] inline void fetchLine(const char *line) { _mm_prefetch(line, _MM_HINT_T1); }

} // namespace gemm_tuned
