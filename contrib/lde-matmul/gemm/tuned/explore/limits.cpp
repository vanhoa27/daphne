// What this CPU can do at best: clock under 512-bit load, port-limited rate of
// every inner step the kernels are built from, and copy bandwidth per cache
// level. The kernels are judged against these numbers, not against each other.
//
//   ./run.sh limits [cpu]

#include <asm/unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl")

namespace {

struct Cycles {
    int fd;
    Cycles() {
        perf_event_attr attr{};
        attr.type = PERF_TYPE_HARDWARE;
        attr.size = sizeof(attr);
        attr.config = PERF_COUNT_HW_CPU_CYCLES;
        attr.exclude_kernel = 1;
        fd = static_cast<int>(syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0));
    }
    uint64_t read() const {
        uint64_t v = 0;
        if (::read(fd, &v, sizeof v) != sizeof v)
            std::abort();
        return v;
    }
} cycles;

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Result {
    double cyclesPerCall, ghz;
};

Result measure(const std::function<void()> &fn) {
    fn();
    size_t calls = 1;
    double seconds = 0;
    uint64_t cyc = 0;
    // The clock needs a few ms to settle at the 512-bit licence.
    for (int warm = 0; warm < 2 || seconds < 0.05; ++warm) {
        const double t0 = now();
        const uint64_t c0 = cycles.read();
        for (size_t i = 0; i < calls; ++i)
            fn();
        cyc = cycles.read() - c0;
        seconds = now() - t0;
        if (seconds < 0.05)
            calls = calls * 2;
    }
    return {double(cyc) / calls, cyc / seconds * 1e-9};
}

constexpr int STEPS = 20000;

// 12 independent chains cover latency 4 on two ports with room to spare.
#define TWELVE(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11)

void fma512() {
#define DECL(i) __m512 r##i = _mm512_setzero_ps();
    TWELVE(DECL)
    __m512 a = _mm512_set1_ps(0.5f), b = _mm512_set1_ps(0.25f);
    for (int s = 0; s < STEPS; ++s) {
#define STEP(i)                                                                                                        \
    r##i = _mm512_fmadd_ps(a, b, r##i);                                                                                \
    asm volatile("" : "+v"(r##i));
        TWELVE(STEP)
    }
#undef STEP
}

void fma256() {
#undef DECL
#define DECL(i) __m256 r##i = _mm256_setzero_ps();
    TWELVE(DECL)
    __m256 a = _mm256_set1_ps(0.5f), b = _mm256_set1_ps(0.25f);
    for (int s = 0; s < STEPS; ++s) {
#define STEP(i)                                                                                                        \
    r##i = _mm256_fmadd_ps(a, b, r##i);                                                                                \
    asm volatile("" : "+x"(r##i));
        TWELVE(STEP)
    }
#undef STEP
#undef DECL
}

#define INT_LOOP(NAME, REG, ZERO, SET, BODY)                                                                           \
    void NAME() {                                                                                                      \
        REG r0 = ZERO, r1 = ZERO, r2 = ZERO, r3 = ZERO, r4 = ZERO, r5 = ZERO, r6 = ZERO, r7 = ZERO, r8 = ZERO,         \
            r9 = ZERO, r10 = ZERO, r11 = ZERO;                                                                         \
        REG a = SET(3), b = SET(5);                                                                                    \
        asm volatile("" : "+v"(a), "+v"(b));                                                                           \
        for (int s = 0; s < STEPS; ++s) {                                                                              \
            BODY(r0) BODY(r1) BODY(r2) BODY(r3) BODY(r4) BODY(r5) BODY(r6) BODY(r7) BODY(r8) BODY(r9) BODY(r10)        \
                BODY(r11)                                                                                              \
        }                                                                                                              \
    }

#define KEEP(x) asm volatile("" : "+v"(x));
// Every step hides its operand from the compiler, which would otherwise move
// the multiplication of two constants out of the loop.
#define I8_STEP(r)                                                                                                     \
    {                                                                                                                  \
        KEEP(a)                                                                                                        \
        __m512i t = _mm512_maddubs_epi16(a, b);                                                                        \
        KEEP(t)                                                                                                        \
        r = _mm512_add_epi16(r, t);                                                                                    \
        KEEP(r)                                                                                                        \
    }
#define I32_STEP(r)                                                                                                    \
    {                                                                                                                  \
        KEEP(a)                                                                                                        \
        __m512i t = _mm512_mullo_epi32(a, b);                                                                          \
        KEEP(t)                                                                                                        \
        r = _mm512_add_epi32(r, t);                                                                                    \
        KEEP(r)                                                                                                        \
    }
#define I64_STEP(r)                                                                                                    \
    {                                                                                                                  \
        KEEP(a)                                                                                                        \
        __m512i t = _mm512_mullo_epi64(a, b);                                                                          \
        KEEP(t)                                                                                                        \
        r = _mm512_add_epi64(r, t);                                                                                    \
        KEEP(r)                                                                                                        \
    }
// Winograd's inner product: two products for one multiplication.
#define I32_WINO(r)                                                                                                    \
    {                                                                                                                  \
        KEEP(a)                                                                                                        \
        __m512i t = _mm512_add_epi32(a, b), u = _mm512_sub_epi32(b, a);                                                \
        KEEP(t)                                                                                                        \
        KEEP(u)                                                                                                        \
        t = _mm512_mullo_epi32(t, u);                                                                                  \
        r = _mm512_add_epi32(r, t);                                                                                    \
        KEEP(r)                                                                                                        \
    }
#define I64_WINO(r)                                                                                                    \
    {                                                                                                                  \
        KEEP(a)                                                                                                        \
        __m512i t = _mm512_add_epi64(a, b), u = _mm512_sub_epi64(b, a);                                                \
        KEEP(t)                                                                                                        \
        KEEP(u)                                                                                                        \
        t = _mm512_mullo_epi64(t, u);                                                                                  \
        r = _mm512_add_epi64(r, t);                                                                                    \
        KEEP(r)                                                                                                        \
    }
INT_LOOP(i8_512, __m512i, _mm512_setzero_si512(), _mm512_set1_epi8, I8_STEP)
INT_LOOP(i32_512, __m512i, _mm512_setzero_si512(), _mm512_set1_epi32, I32_STEP)
INT_LOOP(i64_512, __m512i, _mm512_setzero_si512(), _mm512_set1_epi64, I64_STEP)
INT_LOOP(i32w_512, __m512i, _mm512_setzero_si512(), _mm512_set1_epi32, I32_WINO)
INT_LOOP(i64w_512, __m512i, _mm512_setzero_si512(), _mm512_set1_epi64, I64_WINO)

char *mapHuge(size_t bytes, bool huge) {
    char *raw = static_cast<char *>(
        mmap(nullptr, bytes + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    char *p = reinterpret_cast<char *>((reinterpret_cast<uintptr_t>(raw) + (2 << 20) - 1) & ~uintptr_t((2 << 20) - 1));
    madvise(p, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    std::memset(p, 1, bytes);
    return p;
}

void load512(const char *p, size_t bytes) {
    __m512i acc = _mm512_setzero_si512();
    for (size_t i = 0; i < bytes; i += 256) {
        acc = _mm512_or_si512(acc, _mm512_load_si512(p + i));
        acc = _mm512_or_si512(acc, _mm512_load_si512(p + i + 64));
        acc = _mm512_or_si512(acc, _mm512_load_si512(p + i + 128));
        acc = _mm512_or_si512(acc, _mm512_load_si512(p + i + 192));
    }
    asm volatile("" : : "v"(acc));
}

void copy512(char *d, const char *s, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 64) {
        _mm512_store_si512(d + i, _mm512_load_si512(s + i));
        asm volatile("" : : : "memory");
    }
}

void store512(char *d, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 64) {
        _mm512_store_si512(d + i, _mm512_setzero_si512());
        asm volatile("" : : : "memory");
    }
}

// One block addition of Strassen's algorithm.
void add512(char *d, const char *x, const char *y, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 64) {
        _mm512_store_si512(d + i, _mm512_add_epi64(_mm512_load_si512(x + i), _mm512_load_si512(y + i)));
        asm volatile("" : : : "memory");
    }
}

void stream512(char *d, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 64)
        _mm512_stream_si512(reinterpret_cast<__m512i *>(d + i), _mm512_setzero_si512());
    _mm_sfence();
}

} // namespace

int main() {
    struct Op {
        const char *name;
        void (*fn)();
        double productsPerOp;
    };
    const Op ops[] = {{"f32 fma 256", fma256, 8},           {"f32 fma 512", fma512, 16},
                      {"i8  maddubs+add 512", i8_512, 64},  {"i32 mullo+add 512", i32_512, 16},
                      {"i32 winograd 512", i32w_512, 32},   {"i64 mullo+add 512", i64_512, 8},
                      {"i64 winograd 512", i64w_512, 16}};
    std::printf("%-22s%8s%14s%10s\n", "inner step", "GHz", "products/cyc", "G/s");
    for (const Op &op : ops) {
        const Result r = measure(op.fn);
        const double perCycle = 12.0 * STEPS * op.productsPerOp / r.cyclesPerCall;
        std::printf("%-22s%8.2f%14.2f%10.1f\n", op.name, r.ghz, perCycle, 2 * perCycle * r.ghz);
    }

    std::printf("\nBytes per cycle by total size of the operands. add is per operand.\n");
    std::printf("%-10s%8s%8s%8s%8s%8s%8s   GB/s\n", "size", "load", "store", "copy", "add", "stream", "pages");
    for (bool huge : {true, false}) {
        char *a = mapHuge(256 << 20, huge), *b = mapHuge(256 << 20, huge);
        for (size_t kb : {16, 256, 512, 4096, 16384, 262144}) {
            const size_t bytes = kb << 10;
            const Result ld = measure([&] { load512(a, bytes); });
            const Result st = measure([&] { store512(a, bytes); });
            const Result cp = measure([&] { copy512(b, a, bytes / 2); });
            const size_t third = bytes / 3 / 256 * 256;
            const Result ad = measure([&] { add512(b, a, a + third, third); });
            const Result nt = measure([&] { stream512(a, bytes); });
            std::printf("%-7zuKiB%8.1f%8.1f%8.1f%8.1f%8.1f%8s", kb, bytes / ld.cyclesPerCall, bytes / st.cyclesPerCall,
                        bytes / 2 / cp.cyclesPerCall, third / ad.cyclesPerCall, bytes / nt.cyclesPerCall,
                        huge ? "2M" : "4K");
            std::printf("   %6.1f%6.1f%6.1f%6.1f\n", bytes / ld.cyclesPerCall * ld.ghz,
                        bytes / st.cyclesPerCall * st.ghz, bytes / 2 / cp.cyclesPerCall * cp.ghz,
                        bytes / nt.cyclesPerCall * nt.ghz);
        }
        munmap(a, 256 << 20);
        munmap(b, 256 << 20);
    }
}
