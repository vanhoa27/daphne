// Tests the scratch memory of memory.hpp: threads that come and go, more of them at once
// than there are slices, sizes that grow, and little address space.
//
//   ./run.sh memory            exits with 1 if a product is wrong or memory leaks
//   (ulimit -v 3000000; OMP_NUM_THREADS=4 ./run.sh memory)
//
// And how long the first calls of a process take, compared with later ones:
//
//   OMP_PROC_BIND=close OMP_PLACES=cores PIN=0-23 ./run.sh memory first 2048

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "core/gemm_core.hpp"

using namespace gemm_tuned;

namespace {

int wrong = 0;

// Small integers, so that the result is exact in every type.
template <typename T> struct Product {
    size_t M, N, K;
    std::vector<T> a, b, c;
    Product(size_t m, size_t n, size_t k) : M(m), N(n), K(k), a(m * k), b(k * n), c(m * n, T(-1)) {
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = T(i % 5);
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = T(i % 7);
    }
    void run() { gemm_tuned::run(Problem<T>{M, N, K, a.data(), K, false, b.data(), N, false, c.data(), N}); }
    void check() {
        for (const size_t i : {size_t(0), M / 2, M - 1})
            for (const size_t j : {size_t(0), N / 3, N - 1}) {
                uint64_t sum = 0;
                for (size_t p = 0; p < K; ++p)
                    sum += uint64_t(a[i * K + p]) * uint64_t(b[p * N + j]);
                if (c[i * N + j] != T(sum))
                    __atomic_fetch_add(&wrong, 1, __ATOMIC_RELAXED);
            }
    }
};

template <typename T> void once(size_t m, size_t n, size_t k) {
    Product<T> product(m, n, k);
    product.run();
    product.check();
}

void allTypes(size_t m, size_t n, size_t k) {
    once<float>(m, n, k);
    once<double>(m, n, k);
    once<uint8_t>(m, n, k);
    once<uint32_t>(m, n, k);
    once<uint64_t>(m, n, k);
}

size_t residentKib() {
    std::ifstream status("/proc/self/status");
    for (std::string word; status >> word;)
        if (word == "VmRSS:") {
            size_t kib;
            status >> kib;
            return kib;
        }
    return 0;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <typename T> void first(const char *type, size_t n) {
    Product<T> product(n, n, n);
    std::printf("%-6s", type);
    for (int call = 0; call < 4; ++call) {
        // Like gemm_bench, which checks the result in between.
        product.check();
        const double start = now();
        product.run();
        std::printf(" %7.2f", (now() - start) * 1e3);
    }
    std::puts(" ms");
}

} // namespace

int main(int argc, char **argv) {
    if (argc > 2 && std::string(argv[1]) == "first") {
        const size_t n = std::stoul(argv[2]);
        first<double>("f64", n);
        first<float>("f32", n);
        first<uint8_t>("i8", n);
        first<uint32_t>("i32", n);
        first<uint64_t>("i64", n);
        return 0;
    }
    for (size_t n = 20; n <= 1300; n += n / 3)
        allTypes(n, n + 3, n + 1);
    std::printf("growing sizes: %d wrong\n", wrong);

    const auto worker = [] {
        omp_set_num_threads(1);
        allTypes(130, 170, 150);
    };
    size_t before = 0;
    for (int round = 0; round < 40; ++round) {
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t)
            threads.emplace_back(worker);
        for (auto &thread : threads)
            thread.join();
        if (round == 9)
            before = residentKib();
    }
    const size_t after = residentKib();
    std::printf("320 threads, 8 at a time: %d wrong, resident %zu -> %zu KiB\n", wrong, before, after);

    std::vector<std::thread> many;
    for (int t = 0; t < 150; ++t)
        many.emplace_back(worker);
    for (auto &thread : many)
        thread.join();
    std::printf("150 threads at once: %d wrong\n", wrong);
    // Some slack for what malloc keeps.
    return wrong != 0 || after > before + (64 << 10);
}
