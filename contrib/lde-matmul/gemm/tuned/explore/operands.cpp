// What the memory traffic of each operand costs. With a row skip of 0 all rows of
// an operand are the same one, so it never leaves the cache while the kernel
// executes the same instructions.
//
//   PIN=11 ./run.sh operands
#include <asm/unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/perf_event.h>
#include <unistd.h>
#include "gemm_core.hpp"
using namespace gemm_tuned;
struct Cyc { int fd; Cyc(){ perf_event_attr a{}; a.type=PERF_TYPE_HARDWARE; a.size=sizeof a; a.config=PERF_COUNT_HW_CPU_CYCLES; fd=syscall(__NR_perf_event_open,&a,0,-1,-1,0);} uint64_t r(){uint64_t v; if(read(fd,&v,8)!=8) abort(); return v;} } cyc;
template <typename T> void go(const char *name, size_t M, size_t N, size_t K) {
    T *a = new T[M * K], *b = new T[K * N], *c = new T[M * N];
    for (size_t i = 0; i < M * K; ++i)
        a[i] = i % 7;
    for (size_t i = 0; i < K * N; ++i)
        b[i] = i % 5;
    memset((void *)c, 0, M * N * sizeof(T));
    printf("%s %zux%zux%zu:", name, M, N, K);
    for (int mask = 0; mask < 8; ++mask) {
        uint64_t best = ~0ull;
        for (int rep = 0; rep < 4; ++rep) {
            uint64_t c0 = cyc.r();
            run(Problem<T>{M, N, K, a, mask & 1 ? 0 : K, false, b, mask & 2 ? 0 : N, false, c, mask & 4 ? 0 : N});
            best = std::min(best, cyc.r() - c0);
        }
        printf("  %s%s%s%s %.2f", mask & 1 ? "a" : "", mask & 2 ? "b" : "", mask & 4 ? "c" : "", mask ? " cached" : "all real", double(M) * N * K / best);
    }
    printf("\n"); delete[] a; delete[] b; delete[] c;
}
int main(int argc, char **) { go<double>("f64", 64, 2048, 2048); go<float>("f32", 64, 2048, 2048); if (argc > 1) return 0; go<double>("f64", 2048, 2048, 64); go<float>("f32", 2048, 2048, 64); go<double>("f64", 2048, 2048, 2048); go<float>("f32", 2048, 2048, 2048); go<double>("f64", 1000, 1000, 1000); go<float>("f32", 1000, 1000, 1000); }
