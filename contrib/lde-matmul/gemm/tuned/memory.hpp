#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <sys/mman.h>

namespace gemm_tuned {

constexpr size_t CACHE_LINE = 64;
constexpr size_t HUGE_PAGE = size_t(2) << 20;

// How many rows ahead to prefetch while packing.
constexpr size_t PACK_AHEAD_ROWS = 2;

constexpr size_t roundUp(size_t n, size_t unit) { return (n + unit - 1) / unit * unit; }
constexpr size_t divUp(size_t n, size_t d) { return (n + d - 1) / d; }

// Scratch memory that outlives the call. A fresh buffer per call costs a page
// fault for every 4 KiB of packed data, which is more than packing it. On huge
// pages, a whole cache block needs one TLB entry.
class Scratch {
    char *base = nullptr;
    size_t capacity = 0;

    void release() {
        if (base)
            munmap(base, capacity);
        base = nullptr;
        capacity = 0;
    }

  public:
    Scratch() = default;
    Scratch(const Scratch &) = delete;
    Scratch &operator=(const Scratch &) = delete;
    ~Scratch() { release(); }

    // Valid until the next call. The contents are not preserved.
    template <typename T> T *get(size_t count) {
        const size_t bytes = roundUp(count * sizeof(T), HUGE_PAGE);
        if (bytes > capacity) {
            release();
            // mmap aligns to 4 KiB only: map one huge page more, then return
            // the parts in front of and behind the aligned range.
            const size_t mapped = bytes + HUGE_PAGE;
            void *raw = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw == MAP_FAILED)
                throw std::bad_alloc();
            const auto start = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned = roundUp(start, HUGE_PAGE);
            if (aligned != start)
                munmap(raw, aligned - start);
            if (const size_t tail = start + mapped - (aligned + bytes))
                munmap(reinterpret_cast<void *>(aligned + bytes), tail);
            base = reinterpret_cast<char *>(aligned);
            capacity = bytes;
            // Only a hint: without huge pages everything still works.
            madvise(base, capacity, MADV_HUGEPAGE);
        }
        return reinterpret_cast<T *>(base);
    }
};

} // namespace gemm_tuned
