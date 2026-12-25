// Clock and peak rate by number of busy cores, and how fast each socket reads
// memory of node 0, where all operands of the benchmark live.
//
//   OMP_PROC_BIND=close OMP_PLACES=cores PIN=0-23 ./run.sh allcore
#include <asm/unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <linux/perf_event.h>
#include <omp.h>
#include <unistd.h>
#include <vector>
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,fma,avx2")
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Counter {
    int fd;
    Counter() {
        perf_event_attr a{};
        a.type = PERF_TYPE_HARDWARE;
        a.size = sizeof a;
        a.config = PERF_COUNT_HW_CPU_CYCLES;
        fd = syscall(__NR_perf_event_open, &a, 0, -1, -1, 0);
    }
    ~Counter() { close(fd); }
    uint64_t r() {
        uint64_t v = 0;
        if (read(fd, &v, 8) != 8)
            abort();
        return v;
    }
};
template <int MODE> void work(long n) {
    if constexpr (MODE == 0) {
        __m512 r[12];
        for (auto &x : r)
            x = _mm512_setzero_ps();
        __m512 a = _mm512_set1_ps(0.5f);
        for (long s = 0; s < n; ++s) {
#pragma GCC unroll 12
            for (auto &x : r) {
                x = _mm512_fmadd_ps(a, a, x);
                asm volatile("" : "+v"(x));
            }
        }
    } else if constexpr (MODE == 1) {
        __m256 r[12];
        for (auto &x : r)
            x = _mm256_setzero_ps();
        __m256 a = _mm256_set1_ps(0.5f);
        for (long s = 0; s < n; ++s) {
#pragma GCC unroll 12
            for (auto &x : r) {
                x = _mm256_fmadd_ps(a, a, x);
                asm volatile("" : "+x"(x));
            }
        }
    } else {
        __m512i r[12];
        for (auto &x : r)
            x = _mm512_setzero_si512();
        __m512i a = _mm512_set1_epi64(3);
        for (long s = 0; s < n; ++s) {
#pragma GCC unroll 12
            for (auto &x : r) {
                asm volatile("" : "+v"(a));
                __m512i t = _mm512_add_epi64(a, a), u = _mm512_sub_epi64(a, x);
                asm volatile("" : "+v"(t), "+v"(u));
                x = _mm512_add_epi64(x, _mm512_mullo_epi64(t, u));
                asm volatile("" : "+v"(x));
            }
        }
    }
}
template <int MODE> void run(const char *name, double perStep) {
    for (int t : {1, 2, 4, 8, 12, 24}) {
        double ghz = 0, slow = 1e9;
        double rate = 0;
#pragma omp parallel num_threads(t) reduction(+ : ghz, rate) reduction(min : slow)
        {
            Counter c;
            work<MODE>(3000000);
#pragma omp barrier
            const double t0 = now();
            const uint64_t c0 = c.r();
            const long n = 10000000;
            work<MODE>(n);
            const double dt = now() - t0;
            const double g = (c.r() - c0) / dt * 1e-9;
            ghz += g;
            slow = g;
            rate += 12 * perStep * n / dt * 1e-9;
        }
        printf("%-16s %2d threads  %.2f GHz (slowest %.2f)  %7.1f G/s\n", name, t, ghz / t, slow, rate);
    }
}
int main() {
    run<0>("f32 fma 512", 32);
    run<1>("f32 fma 256", 16);
    run<2>("i64 winograd 512", 32);
    const size_t n = (size_t(1) << 30) / 8;
    double *a = new double[n];
#pragma omp parallel for num_threads(1)
    for (size_t i = 0; i < n; ++i)
        a[i] = 1;
    for (int first : {0, 12})
        for (int t : {1, 4, 12, 24}) {
            if (first == 12 && t == 24)
                continue;
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                double s = 0;
                const double t0 = now();
#pragma omp parallel num_threads(24) reduction(+ : s)
                {
                    const int id = omp_get_thread_num() - first;
                    if (id >= 0 && id < t) {
                        __m512d v = _mm512_setzero_pd();
                        for (size_t i = n / t * id; i + 8 <= n / t * (id + 1); i += 8)
                            v = _mm512_add_pd(v, _mm512_loadu_pd(a + i));
                        s += _mm512_reduce_add_pd(v);
                    }
                }
                best = std::min(best, now() - t0);
                asm volatile("" ::"x"(s));
            }
            printf("read node-0 memory from socket %d, %2d threads: %.1f GB/s\n", first / 12, t, n * 8 / best * 1e-9);
        }
}
