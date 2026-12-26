#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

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

// A row skip for cols elements that keeps rows from sharing an L1 set: whole
// cache lines, and an odd number of them.
template <typename T> constexpr size_t rowSkipFor(size_t cols) {
    const size_t line = CACHE_LINE / sizeof(T), lines = divUp(cols, line);
    return (lines | 1) * line;
}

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
// nothing, or if it takes an additional tile and there are too few vectors to make up for
// it. A tile has up to vectorsPerTile, but the first vector gets one of its own.
template <typename T>
size_t columnsToLine(const T *c, size_t ldc, size_t columns, size_t W, size_t vectorsPerTile,
                     size_t vectorsForOneMore) {
    const size_t toLine = -reinterpret_cast<uintptr_t>(c) % (W * sizeof(T)) / sizeof(T);
    // Then at least every other row starts like the first.
    const bool rowsAlike = ldc * sizeof(T) % (CACHE_LINE / 2) == 0;
    if (toLine == 0 || toLine >= columns || !rowsAlike)
        return W;
    const size_t usual = divUp(columns, W), others = divUp(columns - toLine, W);
    return usual >= vectorsForOneMore || divUp(others, vectorsPerTile) < divUp(usual, vectorsPerTile) ? toLine : W;
}

// For tests: every scratch buffer ends right before a page that cannot be used.
#ifdef GEMM_TUNED_GUARDED
constexpr bool GUARDED = true;
#else
constexpr bool GUARDED = false;
#endif

// Address space without memory: pages do not count before they are used. On huge pages, a
// whole cache block needs one TLB entry. That is only a hint, without them everything still
// works. Returns nullptr if there is not enough.
inline char *reserveMemory(size_t bytes) {
    void *start = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (start == MAP_FAILED)
        return nullptr;
    madvise(start, bytes, MADV_HUGEPAGE);
    return static_cast<char *>(start);
}

// Memory that a thread keeps until it ends. It only grows. See Slices for where it is from.
class Arena {
    // At the start of a reservation that belongs to this thread alone.
    struct Reservation {
        size_t bytes;
        Reservation *before;
    };
    char *slice = nullptr;
    Reservation *last = nullptr;
    char *next = nullptr, *end = nullptr;

    void grow(size_t bytes);

  public:
    char *take(size_t bytes) {
        if (bytes > size_t(end - next))
            grow(bytes);
        char *taken = next;
        next += bytes;
        return taken;
    }
    void release();
};
// Without a destructor: registering one for each of 24 threads takes 10 ms.
inline constinit thread_local Arena arena;

// One reservation for all threads, cut into slices.
//
// Reserving memory needs a lock of the whole process, and the kernel also holds that while
// it clears a fresh page, up to 1 ms for a huge one if the core comes out of its sleep. When
// every buffer of every thread was a reservation of its own, 24 threads waited for each
// other for 40 ms in a first call, longer than 4096 x 4096 x 4096 takes for bytes.
class Slices {
    std::mutex access;
    std::vector<char *> unused;
    pthread_key_t ending;

    Slices() {
        pthread_key_create(&ending, [](void *ended) { static_cast<Arena *>(ended)->release(); });
        const size_t count = 16 + size_t(std::max(sysconf(_SC_NPROCESSORS_CONF), 48L));
        if (char *start = reserveMemory(count * BYTES + HUGE_PAGE)) {
            start += -reinterpret_cast<uintptr_t>(start) % HUGE_PAGE;
            for (size_t i = count; i-- > 0;)
                unused.push_back(start + i * BYTES);
        }
    }

  public:
    static constexpr size_t BYTES = size_t(256) << 20;

    // Never destroyed, because threads may outlive the end of main().
    static Slices &get() {
        static Slices &slices = *new Slices;
        return slices;
    }

    // For this thread, whose arena is released when it ends. Or nullptr, if none is left.
    char *take() {
        pthread_setspecific(ending, &arena);
        const std::lock_guard<std::mutex> guard(access);
        if (unused.empty())
            return nullptr;
        char *slice = unused.back();
        unused.pop_back();
        return slice;
    }

    void giveBack(char *slice) {
        madvise(slice, BYTES, MADV_DONTNEED);
        if (GUARDED)
            mprotect(slice, BYTES, PROT_READ | PROT_WRITE);
        const std::lock_guard<std::mutex> guard(access);
        unused.push_back(slice);
    }
};

inline void Arena::grow(size_t bytes) {
    if (!slice && (slice = Slices::get().take())) {
        next = slice;
        end = slice + Slices::BYTES;
        if (bytes <= Slices::BYTES)
            return;
    }
    // Without a slice, address space may be limited.
    const size_t least = bytes + 2 * HUGE_PAGE;
    size_t size = std::max(slice ? Slices::BYTES : 0, 2 * least);
    char *start;
    while (!(start = reserveMemory(size))) {
        if (size == least)
            throw std::bad_alloc();
        size = std::max(size / 4, least);
    }
    last = new (start) Reservation{size, last};
    next = start + sizeof(Reservation);
    next += -reinterpret_cast<uintptr_t>(next) % HUGE_PAGE;
    end = start + size;
}

inline void Arena::release() {
    if (slice)
        Slices::get().giveBack(slice);
    while (last) {
        Reservation *const reservation = last;
        last = reservation->before;
        munmap(reservation, reservation->bytes);
    }
    *this = Arena();
}

// Scratch memory that outlives the call. A fresh buffer per call costs a page fault for
// every 4 KiB of packed data, which is more than packing it.
class Scratch {
    char *base = nullptr;
    size_t capacity = 0;

  public:
    // Valid until the next call. The contents are not preserved. The start is aligned to
    // cache lines.
    template <typename T> T *get(size_t count) {
        const size_t bytes = count * sizeof(T);
        if (bytes > capacity) {
            // Twice as much as before at least, so that what is left behind stays small.
            const size_t grown = roundUp(std::max(bytes, 2 * capacity), 4096);
            base = arena.take(grown + (GUARDED ? 4096 : 0));
            capacity = grown;
            if (GUARDED)
                mprotect(base + grown, 4096, PROT_NONE);
        }
        return reinterpret_cast<T *>(GUARDED ? base + capacity - roundUp(bytes, CACHE_LINE) : base);
    }
};

} // namespace gemm_tuned
