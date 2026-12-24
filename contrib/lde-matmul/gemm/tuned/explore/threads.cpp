// How evenly the threads finish: the time each one spends on its tile, relative
// to the slowest, for the fastest of some calls.
//
//   OMP_PROC_BIND=close OMP_PLACES=cores PIN=0-23 ./run.sh threads f32 2048 24

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gemm_core.hpp"

using namespace gemm_tuned;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> void go(size_t n, int threads) {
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
            std::printf(" %2.0f/%-3.0f", 100 * (bestBegin[t] - bestStart) / best, 100 * (bestEnd[t] - bestStart) / best);
            sum += (bestEnd[t] - bestBegin[t]) / best;
        }
        std::printf("  busy %.0f%%\n", 100 * sum / std::min(12, threads - s));
    }
}

int main(int argc, char **argv) {
    const std::string type = argc > 1 ? argv[1] : "f32";
    const size_t n = argc > 2 ? std::stoul(argv[2]) : 2048;
    const int threads = argc > 3 ? std::stoi(argv[3]) : 24;
    omp_set_num_threads(threads);
    if (type == "f32")
        go<float>(n, threads);
    else if (type == "f64")
        go<double>(n, threads);
    else if (type == "i8")
        go<uint8_t>(n, threads);
    else if (type == "i32")
        go<uint32_t>(n, threads);
    else
        go<uint64_t>(n, threads);
}
