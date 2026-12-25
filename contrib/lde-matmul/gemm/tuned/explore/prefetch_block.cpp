// Does a software prefetch, spread over the computation before it, leave a block
// of a large matrix in L2? Packs each block cold, after such a prefetch, and once
// more right after that.
//
//   PIN=11 ./run.sh prefetch_block
#include <algorithm>
#include <asm/unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <linux/perf_event.h>
#include <sys/mman.h>
#include <unistd.h>
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl")
struct Counter {
    int fd;
    Counter(uint32_t type, uint64_t config) {
        perf_event_attr a{};
        a.type = type;
        a.size = sizeof a;
        a.config = config;
        fd = syscall(__NR_perf_event_open, &a, 0, -1, -1, 0);
    }
    uint64_t r() {
        uint64_t v = 0;
        if (read(fd, &v, 8) != 8)
            abort();
        return v;
    }
} cyc(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES);
using T = double;
constexpr size_t W = 8, NR = 32;
size_t n = 2048;
double *src, *dst, *work;
__attribute__((noinline)) void pack(const T *s, size_t kc, size_t nc) {
    for (size_t p = 0; p < kc; ++p)
        for (size_t j = 0; j < nc; j += NR)
            for (size_t v = 0; v < NR; v += W)
                _mm512_store_pd(dst + j * kc + p * NR + v, _mm512_loadu_pd(s + p * n + j + v));
}
// ~pace cycles of multiply-adds with 4 L2 loads per 12 cycles, like the kernel
__attribute__((noinline)) double spin(size_t steps, const char *const *pf, int every, bool loads) {
    __m512d a[8];
    for (auto &x : a)
        x = _mm512_setzero_pd();
    const __m512d m = _mm512_set1_pd(0.5);
    const double *w = work;
    const double *end = work + (256 << 10) / 8;
    for (size_t s = 0; s < steps; ++s) {
        for (int r = 0; r < 3; ++r)
            for (auto &x : a) {
                x = _mm512_fmadd_pd(x, m, m);
                asm volatile("" : "+v"(x));
            }
        if (loads) {
            for (int v = 0; v < 4; ++v) {
                __m512d t = _mm512_load_pd(w + v * 8);
                asm volatile("" ::"v"(t));
            }
            w += 32;
            if (w == end)
                w = work;
        }
        if (pf && s % every == 0)
            _mm_prefetch(pf[s / every], _MM_HINT_T1);
    }
    return a[0][0];
}

int main() {
    src = new T[n * n + 64];
    for (size_t i = 0; i < n * n + 64; ++i)
        src[i] = i;
    auto huge = [](size_t b) {
        void *raw = mmap(nullptr, b + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        T *p = (T *)(((uintptr_t)raw + (2 << 20) - 1) & ~(uintptr_t)((2 << 20) - 1));
        madvise(p, b, MADV_HUGEPAGE);
        memset(p, 0, b);
        return p;
    };
    dst = huge(4 << 20);
    work = huge(4 << 20);
    for (size_t nc : {128, 256, 512, 1024})
        for (size_t kc : {16, 32, 64, 128}) {
            const size_t lines = kc * (nc / 8 + 1);
            const char **list = new const char *[lines + 8];
            double r[2], q[2];
            for (int mode = 0; mode < 2; ++mode) {
                uint64_t tSpin = 0, tPack = 0, tCold = 0;
                size_t blocks = 0;
                for (size_t p = 0; p + kc <= n; p += kc)
                    for (size_t j = 0; j < n; j += nc) {
                        const T *s = src + p * n + j;
                        size_t k = 0;
                        for (size_t r = 0; r < kc; ++r)
                            for (size_t l = 0; l <= nc / 8; ++l)
                                list[k++] = (const char *)(s + r * n) + l * 64;
                        uint64_t c0 = cyc.r();
                        spin(lines * 2, mode ? list : nullptr, 2, false);
                        uint64_t c1 = cyc.r();
                        pack(s, kc, nc);
                        uint64_t c2 = cyc.r();
                        pack(s, kc, nc);
                        uint64_t c3 = cyc.r();
                        tSpin += c1 - c0;
                        tPack += c2 - c1;
                        tCold += c3 - c2;
                        ++blocks;
                    }
                r[mode] = double(kc * nc * 8) * blocks / tPack;
                q[mode] = double(kc * nc * 8) * blocks / tCold;
            }
            printf("nc=%4zu kc=%4zu (%4zu KiB)  pack without %.2f, after prefetch %.2f, second time %.2f B/cycle\n", nc,
                   kc, kc * nc * 8 / 1024, r[0], r[1], q[1]);
            delete[] list;
        }
}
