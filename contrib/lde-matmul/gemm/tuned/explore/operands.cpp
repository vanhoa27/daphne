// What the memory traffic of each operand costs. With a row skip of 0 all rows of
// an operand are the same one, so it never leaves the cache while the kernel
// executes the same instructions.
//
//   PIN=11 ./run.sh operands [types [shapes]]
#include "core/gemm_core.hpp"
#include <asm/unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/perf_event.h>
#include <sstream>
#include <string>
#include <unistd.h>
using namespace gemm_tuned;
struct Cyc {
    int fd;
    Cyc() {
        perf_event_attr a{};
        a.type = PERF_TYPE_HARDWARE;
        a.size = sizeof a;
        a.config = PERF_COUNT_HW_CPU_CYCLES;
        fd = syscall(__NR_perf_event_open, &a, 0, -1, -1, 0);
    }
    uint64_t r() {
        uint64_t v;
        if (read(fd, &v, 8) != 8)
            abort();
        return v;
    }
} cyc;
template <typename T> void go(const char *name, size_t M, size_t N, size_t K) {
    T *a = new T[M * K], *b = new T[K * N], *c = new T[M * N];
    for (size_t i = 0; i < M * K; ++i)
        a[i] = i % 7;
    for (size_t i = 0; i < K * N; ++i)
        b[i] = i % 5;
    memset((void *)c, 0, M * N * sizeof(T));
    printf("%s %zux%zux%zu:", name, M, N, K);
    // MASK=7 REPS=50 under perf profiles the instructions alone.
    const int only = std::getenv("MASK") ? std::atoi(std::getenv("MASK")) : -1;
    const int reps = std::getenv("REPS") ? std::atoi(std::getenv("REPS")) : 4;
    for (int mask = 0; mask < 8; ++mask) {
        if (only >= 0 && mask != only)
            continue;
        uint64_t best = ~0ull;
        for (int rep = 0; rep < reps; ++rep) {
            uint64_t c0 = cyc.r();
            run(Problem<T>{M, N, K, a, mask & 1 ? 0 : K, false, b, mask & 2 ? 0 : N, false, c, mask & 4 ? 0 : N});
            best = std::min(best, cyc.r() - c0);
        }
        printf("  %s%s%s%s %.2f", mask & 1 ? "a" : "", mask & 2 ? "b" : "", mask & 4 ? "c" : "",
               mask ? " cached" : "all real", double(M) * N * K / best);
    }
    printf("\n");
    delete[] a;
    delete[] b;
    delete[] c;
}
int main(int argc, char **argv) {
    const std::string types = argc > 1 ? argv[1] : "f32,f64,i8,i32,i64";
    std::stringstream shapes(argc > 2 ? argv[2]
                                      : "1000x1000x1000,2048x2048x2048,64x2048x2048,2048x64x2048,2048x2048x64");
    for (std::string shape; std::getline(shapes, shape, ',');) {
        size_t M, N, K;
        if (std::sscanf(shape.c_str(), "%zux%zux%zu", &M, &N, &K) != 3)
            return 1;
        const auto wanted = [&](const char *t) {
            return ("," + types + ",").find("," + std::string(t) + ",") != std::string::npos;
        };
        if (wanted("f32"))
            go<float>("f32", M, N, K);
        if (wanted("f64"))
            go<double>("f64", M, N, K);
        if (wanted("i8"))
            go<int8_t>("i8", M, N, K);
        if (wanted("i32"))
            go<int32_t>("i32", M, N, K);
        if (wanted("i64"))
            go<int64_t>("i64", M, N, K);
    }
}
