// What each thread does during its tile: time, clock, instructions per cycle and cache
// misses, for the fastest of some calls, or the median.
//
//   OMP_PROC_BIND=close OMP_PLACES=cores PIN=0-23 ./run.sh threadcounters f32 500 24 [cold] [median]
//
// cold: before each call, one thread goes over all operands, like gemm_bench does.
// Otherwise calls follow each other, and those of the first second do not count. Cores
// that were idle start at 1 GHz and take a while to speed up.

#include <algorithm>
#include <asm/unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/perf_event.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "gemm_core.hpp"

using namespace gemm_tuned;

namespace {

struct Event {
    const char *name;
    uint32_t type;
    uint64_t config;
};
// Raw events of Skylake-SP: umask, then event.
constexpr Event EVENTS[] = {
    {"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    // l2_rqsts: demand_data_rd_miss, rfo_miss, pf_miss
    {"L2 reads", PERF_TYPE_RAW, 0x2124},
    {"writes", PERF_TYPE_RAW, 0x2224},
    {"prefetches", PERF_TYPE_RAW, 0x3824},
    {"throttled", PERF_TYPE_RAW, 0x4028},     // core_power.throttle
};
constexpr size_t COUNT = std::size(EVENTS);

struct Sample {
    double begin = 0, end = 0;
    uint64_t counts[COUNT] = {};
};

thread_local const volatile perf_event_mmap_page *pages[COUNT] = {};

// Directly from the counters. With a system call per counter, the cores fell back to
// 1 GHz, because small products took less time than the calls.
void read(uint64_t (&counts)[COUNT]) {
    for (size_t e = 0; e < COUNT; ++e) {
        if (!pages[e]) {
            perf_event_attr attr{};
            attr.type = EVENTS[e].type;
            attr.size = sizeof(attr);
            attr.config = EVENTS[e].config;
            attr.exclude_kernel = 1;
            const int fd = static_cast<int>(syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0));
            void *page = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, 0);
            if (page == MAP_FAILED) {
                std::perror("perf");
                std::exit(1);
            }
            pages[e] = static_cast<const volatile perf_event_mmap_page *>(page);
        }
        const auto &page = *pages[e];
        uint32_t lock, index;
        do {
            lock = page.lock;
            __asm__ volatile("" ::: "memory");
            index = page.index;
            counts[e] = page.offset;
            if (index) {
                const int unused = 64 - page.pmc_width;
                counts[e] += uint64_t(int64_t(__builtin_ia32_rdpmc(int(index - 1)) << unused) >> unused);
            }
            __asm__ volatile("" ::: "memory");
        } while (page.lock != lock);
    }
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> void go(size_t n, int threads, bool cold, bool median) {
    T *a = new T[n * n], *b = new T[n * n], *c = new T[n * n];
    for (size_t i = 0; i < n * n; ++i) {
        a[i] = T(i % 7);
        b[i] = T(i % 5);
    }
    std::memset((void *)c, 0, n * n * sizeof(T));
    const Problem<T> pr{n, n, n, a, n, false, b, n, false, c, n};
    struct Call {
        double seconds, start;
        std::vector<Sample> samples;
    };
    std::vector<Call> calls;
    // Also while warming up: opening the counters lets the clock drop again.
    const auto measured = [&] {
        std::vector<Sample> samples(threads);
        const double start = now();
        runThreads(pr, [&](int t, bool done) {
            Sample &s = samples[t];
            uint64_t counts[COUNT];
            if (done)
                s.end = now();
            read(counts);
            for (size_t e = 0; e < COUNT; ++e)
                s.counts[e] = counts[e] - s.counts[e];
            if (!done)
                s.begin = now();
        });
        return Call{now() - start, start, samples};
    };
    if (!cold)
        for (const double start = now(); now() - start < 1;)
            measured();
    for (int rep = 0; rep < 41; ++rep) {
        if (cold) {
            T sum = 0;
            for (int pass = 0; pass < 2; ++pass)
                for (size_t i = 0; i < n * n; ++i)
                    sum += a[i] + b[i];
            volatile T keep = sum;
            (void)keep;
            std::memset((void *)c, 0xFF, n * n * sizeof(T));
        }
        calls.push_back(measured());
    }
    std::sort(calls.begin(), calls.end(), [](const Call &x, const Call &y) { return x.seconds < y.seconds; });
    const Call &call = calls[median ? calls.size() / 2 : 0];
    const ThreadGrid grid = chooseGrid<T>(threads, n, n, n);
    std::printf("n=%zu, %d threads, grid %zu x %zu x %zu: %.1f us = %.0f G/s\nthread  begin    end   GHz   IPC  throttled", n,
                threads, grid.rows, grid.cols, grid.depths, call.seconds * 1e6, 2.0 * n * n * n / call.seconds * 1e-9);
    for (size_t e = 2; e + 1 < COUNT; ++e)
        std::printf(" %11s", EVENTS[e].name);
    std::puts("");
    for (int t = 0; t < threads; ++t) {
        const Sample &s = call.samples[t];
        if (s.end == 0)
            continue;
        std::printf("%6d %6.1f %6.1f %5.2f %5.2f %9.0f%%", t, (s.begin - call.start) * 1e6, (s.end - call.start) * 1e6,
                    s.counts[0] / (s.end - s.begin) * 1e-9, double(s.counts[1]) / s.counts[0],
                    100.0 * s.counts[COUNT - 1] / s.counts[0]);
        for (size_t e = 2; e + 1 < COUNT; ++e)
            std::printf(" %11llu", static_cast<unsigned long long>(s.counts[e]));
        std::puts("");
    }
}

} // namespace

int main(int argc, char **argv) {
    const std::string type = argc > 1 ? argv[1] : "f32";
    const size_t n = argc > 2 ? std::stoul(argv[2]) : 500;
    const int threads = argc > 3 ? std::stoi(argv[3]) : 24;
    bool cold = false, median = false;
    for (int i = 4; i < argc; ++i)
        (std::string(argv[i]) == "cold" ? cold : median) = true;
    omp_set_num_threads(threads);
    if (type == "f32")
        go<float>(n, threads, cold, median);
    else if (type == "f64")
        go<double>(n, threads, cold, median);
    else if (type == "i8")
        go<uint8_t>(n, threads, cold, median);
    else if (type == "i32")
        go<uint32_t>(n, threads, cold, median);
    else
        go<uint64_t>(n, threads, cold, median);
}
