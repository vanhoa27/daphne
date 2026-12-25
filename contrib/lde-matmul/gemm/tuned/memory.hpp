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

// Dividing 64-bit numbers takes 40 cycles or more on this CPU, 32-bit ones a quarter
// of that. The drivers divide often enough for this to show in small products.
constexpr size_t divide(size_t n, size_t d) {
    return __builtin_constant_p(d) || (n | d) >> 32 ? n / d : uint32_t(n) / uint32_t(d);
}
constexpr size_t divUp(size_t n, size_t d) { return divide(n + d - 1, d); }
constexpr size_t roundUp(size_t n, size_t unit) { return divUp(n, unit) * unit; }

// The size of the parts when n is cut evenly into as few as possible, of at most
// that size.
constexpr size_t evenPart(size_t n, size_t most) { return n <= most ? n : divUp(n, divUp(n, most)); }

// Cuts n into parts whose sizes differ by one at most, the smaller ones first. A last
// tile of one or two rows would leave most of the latency of its operations idle.
class EvenCut {
    size_t smaller, firstLarger;

  public:
    constexpr EvenCut(size_t n, size_t parts)
        : smaller(parts <= 1 ? n : divide(n, parts)), firstLarger(parts - (n - smaller * parts)) {}
    constexpr size_t operator[](size_t part) const { return smaller + (part >= firstLarger); }
};

// Cuts n into parts of size most, but the last two parts are even. Nearly as good as
// EvenCut, and it takes no division if most is a constant, which small products notice.
class CutWithEvenEnd {
    size_t count, most, lastTwo;

  public:
    constexpr CutWithEvenEnd(size_t n, size_t mostPerPart)
        : count(n <= mostPerPart ? 1 : divUp(n, mostPerPart)), most(mostPerPart),
          lastTwo(count == 1 ? 2 * n : n - (count - 2) * mostPerPart) {}
    constexpr size_t parts() const { return count; }
    constexpr size_t operator[](size_t part) const {
        return part + 2 < count ? most : part + 2 == count ? divUp(lastTwo, 2) : lastTwo / 2;
    }
};

// A 64-byte vector that is not aligned touches two cache lines, and large blocks from
// malloc start 16 bytes behind a line. So the first of several vectors along the rows of
// C should be narrower. Returns its width: up to the next line, or W if that changes
// nothing, or if it takes an additional vector and there are too few to make up for it.
template <typename T>
size_t columnsToLine(const T *c, size_t ldc, size_t columns, size_t W, size_t vectorsForOneMore) {
    const size_t toLine = -reinterpret_cast<uintptr_t>(c) % (W * sizeof(T)) / sizeof(T);
    // Then at least every other row starts like the first.
    const bool rowsAlike = ldc * sizeof(T) % (CACHE_LINE / 2) == 0;
    if (toLine == 0 || toLine >= columns || !rowsAlike)
        return W;
    const size_t usual = divUp(columns, W);
    return usual >= vectorsForOneMore || divUp(columns - toLine, W) < usual ? toLine : W;
}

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
