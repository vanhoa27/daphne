// How evenly the threads finish: the time each one spends on its tile, relative
// to the slowest, for the fastest of some calls.
//
//   OMP_PROC_BIND=close OMP_PLACES=cores PIN=0-23 ./run.sh threads f32 2048 24 [cold]
//
// cold: before each call, one thread goes over all operands, like gemm_bench does.
// Or only a part of that: "sleep" 100 ms, "read" A and B, "write" C.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/gemm_core.hpp"

using namespace gemm_tuned;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> void go(size_t n, int threads, const std::string &before) {
    T *a = new T[n * n], *b = new T[n * n], *c = new T[n * n];
    for (size_t i = 0; i < n * n; ++i) {
        a[i] = T(i % 7);
        b[i] = T(i % 5);
    }
    std::memset((void *)c, 0, n * n * sizeof(T));
    const Problem<T> pr{n, n, n, a, n, false, b, n, false, c, n};
    std::vector<double> begin(threads), end(threads), bestBegin, bestEnd;
    double best = 1e30, bestStart = 0;
    for (int rep = 0; rep < 12; ++rep) {
        if (before == "sleep")
            usleep(100000);
        if (before == "cold" || before == "read") {
            T sum = 0;
            for (int pass = 0; pass < 2; ++pass)
                for (size_t i = 0; i < n * n; ++i)
                    sum += a[i] + b[i];
            volatile T keep = sum;
            (void)keep;
        }
        if (before == "cold" || before == "write")
            std::memset((void *)c, 0xFF, n * n * sizeof(T));
        const double t0 = now();
        runThreads(pr, [&](int t, bool done) { (done ? end : begin)[t] = now(); });
        const double t = now() - t0;
        if (t < best)
            best = t, bestStart = t0, bestBegin = begin, bestEnd = end;
    }
    std::printf("n=%zu, %d threads: %.2f ms = %.0f G/s\n", n, threads, best * 1e3, 2.0 * n * n * n / best * 1e-9);
    for (int s = 0; s < threads; s += 12) {
        double sum = 0;
        std::printf("  start/end %% of threads %2d..:", s);
        for (int t = s; t < std::min(threads, s + 12); ++t) {
            std::printf(" %2.0f/%-3.0f", 100 * (bestBegin[t] - bestStart) / best,
                        100 * (bestEnd[t] - bestStart) / best);
            sum += (bestEnd[t] - bestBegin[t]) / best;
        }
        std::printf("  busy %.0f%%\n", 100 * sum / std::min(12, threads - s));
    }
}

int main(int argc, char **argv) {
    const std::string type = argc > 1 ? argv[1] : "f32";
    const size_t n = argc > 2 ? std::stoul(argv[2]) : 2048;
    const int threads = argc > 3 ? std::stoi(argv[3]) : 24;
    const std::string before = argc > 4 ? argv[4] : "";
    omp_set_num_threads(threads);
    if (type == "f32")
        go<float>(n, threads, before);
    else if (type == "f64")
        go<double>(n, threads, before);
    else if (type == "i8")
        go<uint8_t>(n, threads, before);
    else if (type == "i32")
        go<uint32_t>(n, threads, before);
    else
        go<uint64_t>(n, threads, before);
}
