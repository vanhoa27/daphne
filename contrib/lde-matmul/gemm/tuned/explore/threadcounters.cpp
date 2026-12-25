// What each thread does during its tile: time, clock, instructions per cycle and cache
// misses, for the fastest of some calls, or the median.
//
//   OMP_PROC_BIND=close OMP_PLACES=cores PIN=0-23 ./run.sh threadcounters f32 500 24 [cold] [median]
//
// cold: before each call, one thread goes over all operands, like gemm_bench does.

#include <algorithm>
#include <asm/unistd.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <linux/perf_event.h>
#include <string>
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
    {"L2 misses", PERF_TYPE_RAW, 0x3F24},     // l2_rqsts.miss
    {"L2 victims", PERF_TYPE_RAW, 0x40F0},    // l2_trans.l2_wb
    {"L3 misses", PERF_TYPE_RAW, 0x412E},     // longest_lat_cache.miss
    {"throttled", PERF_TYPE_RAW, 0x4028},     // core_power.throttle
};
constexpr size_t COUNT = std::size(EVENTS);

struct Sample {
    double begin = 0, end = 0;
    uint64_t counts[COUNT] = {};
};

thread_local int descriptors[COUNT] = {};

void read(uint64_t (&counts)[COUNT]) {
    for (size_t e = 0; e < COUNT; ++e) {
        if (!descriptors[e]) {
            perf_event_attr attr{};
            attr.type = EVENTS[e].type;
            attr.size = sizeof(attr);
            attr.config = EVENTS[e].config;
            attr.exclude_kernel = 1;
            descriptors[e] = static_cast<int>(syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0));
        }
        if (::read(descriptors[e], &counts[e], sizeof counts[e]) != sizeof counts[e])
            counts[e] = 0;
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
        calls.push_back({now() - start, start, samples});
    }
    std::sort(calls.begin(), calls.end(), [](const Call &x, const Call &y) { return x.seconds < y.seconds; });
    const Call &call = calls[median ? calls.size() / 2 : 0];
    std::printf("n=%zu, %d threads: %.1f us = %.0f G/s\nthread  begin    end   GHz   IPC  throttled", n, threads,
                call.seconds * 1e6, 2.0 * n * n * n / call.seconds * 1e-9);
    for (size_t e = 2; e + 1 < COUNT; ++e)
        std::printf(" %11s", EVENTS[e].name);
    std::puts("");
    for (int t = 0; t < threads; ++t) {
        const Sample &s = call.samples[t];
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
