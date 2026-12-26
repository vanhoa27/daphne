// Checks that a product of floats has the same bits however late some of its threads start. Rows
// move from one thread to another then, see share.hpp, and all of them have to compute a row in
// the same way: adding up inner indices in other blocks rounds differently.
//
//   OMP_PROC_BIND=close OMP_PLACES=cores ./run.sh repeat [seconds] [seed]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unistd.h>
#include <vector>

#include "core/gemm_core.hpp"

using namespace gemm_tuned;

namespace {

std::mt19937_64 rng;

size_t between(double least, double most) {
    return size_t(least * std::pow(most / least, std::uniform_real_distribution<double>()(rng)));
}

template <typename T> bool check(const char *type) {
    size_t M, N, K;
    do {
        M = between(20, 3000), N = between(20, 3000), K = between(20, 3000);
    } while (M * N * K < 5000000 || M * N * K > 1500000000);
    const bool ta = rng() % 2, tb = rng() % 2;
    std::vector<T> a(M * K), b(K * N), once(M * N), again(M * N);
    for (auto *operand : {&a, &b})
        for (T &x : *operand)
            x = T(double(rng() >> 11) * 0x1p-53 - 0.5);
    const size_t threads = 2 + rng() % 23;
    omp_set_num_threads(int(threads));
    Problem<T> pr{M, N, K, a.data(), ta ? M : K, ta, b.data(), tb ? K : N, tb, once.data(), N};
    runThreads(pr);
    // Aligned like the first, because that decides where columns are cut.
    std::vector<T> memory(M * N + 64);
    T *aligned = memory.data();
    while ((reinterpret_cast<uintptr_t>(aligned) - reinterpret_cast<uintptr_t>(once.data())) % 64)
        ++aligned;
    pr.C = aligned;
    for (int run = 0; run < 4; ++run) {
        std::vector<useconds_t> delays(threads);
        for (useconds_t &delay : delays)
            delay = rng() % 3 ? 0 : useconds_t(rng() % 3000);
        runThreads(pr, [&](int thread, bool done) {
            if (!done && delays[thread])
                usleep(delays[thread]);
        });
        if (std::memcmp(aligned, once.data(), M * N * sizeof(T))) {
            size_t different = 0;
            for (size_t i = 0; i < M * N; ++i)
                different += aligned[i] != once[i];
            std::printf("DIFFERENT %s %c%c %zux%zux%zu, %zu threads: %zu elements\n", type, ta ? 'T' : 'N',
                        tb ? 'T' : 'N', M, N, K, threads, different);
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    const double seconds = argc > 1 ? std::stod(argv[1]) : 20;
    rng.seed(argc > 2 ? std::stoull(argv[2]) : 1);
    size_t cases = 0, different = 0;
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
        different += !(cases % 2 ? check<double>("f64") : check<float>("f32"));
        ++cases;
    }
    std::printf("%zu cases, %zu different\n", cases, different);
    return different != 0;
}
