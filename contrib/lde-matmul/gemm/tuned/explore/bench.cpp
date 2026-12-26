// Times the kernel without DAPHNE, one line per case:
//
//   type trans MxNxK threads seconds GHz products/cycle G/s
//
//   ./run.sh bench --shapes=256,1000,64x2048x2048 --types=f32,i64 --trans=NN,TT
//       --threads=1,24 --reps=3 --time=0.05 --small
//
// --cold does what gemm_bench does between two repetitions: one thread goes over all
// operands for a while, and the others fall asleep. At 24 threads that matters.
//
// Operands are filled like those of gemm_bench. --small draws integers from 0..100
// instead of the whole value range. All operands start --offset=16 bytes behind the start
// of a page, like any large block from malloc. That matters: drivers that work in place
// differ by up to 10% between offsets, and blocks from the heap have any multiple of 16.
// --offset=16,0,16 sets them for A, B and C. --wider=n lets the rows of all
// operands be n elements further apart than they have to, as in a part of a larger matrix.
// GEMM_TUNED_ISA=avx2 times the AVX2 path.

#include <algorithm>
#include <asm/unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/perf_event.h>
#include <memory>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/gemm_core.hpp"

namespace {

struct Options {
    std::vector<std::string> shapes{"1000"}, types{"f32", "f64", "i8", "i32", "i64"}, trans{"NN"}, threads{"1"};
    int reps = 3;
    double time = 0.05;
    size_t wider = 0, offset[3] = {16, 16, 16};
    bool fullRange = true, cold = false;
};

std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> parts;
    std::stringstream in(s);
    for (std::string part; std::getline(in, part, sep);)
        parts.push_back(part);
    return parts;
}

// Core cycles of this thread, so results do not depend on the turbo bin that
// the load of other users happens to allow.
struct CycleCounter {
    int fd;
    CycleCounter() {
        perf_event_attr attr{};
        attr.type = PERF_TYPE_HARDWARE;
        attr.size = sizeof(attr);
        attr.config = PERF_COUNT_HW_CPU_CYCLES;
        fd = static_cast<int>(syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0));
    }
    uint64_t read() const {
        uint64_t v = 0;
        return ::read(fd, &v, sizeof v) == sizeof v ? v : 0;
    }
} cycleCounter;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <typename T> struct Matrix {
    std::unique_ptr<char, decltype(&std::free)> block;
    T *first;
    Matrix(size_t n, size_t offset)
        : block(static_cast<char *>(std::aligned_alloc(4096, (n * sizeof(T) + offset + 4095) / 4096 * 4096)),
                &std::free),
          first(reinterpret_cast<T *>(block.get() + offset)) {}
    T *get() const { return first; }
    T &operator[](size_t i) const { return first[i]; }
};

template <typename T> Matrix<T> randomMatrix(size_t n, uint64_t seed, size_t offset, bool fullRange) {
    Matrix<T> m(n, offset);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < n; ++i)
        m[i] = fullRange && !std::is_floating_point_v<T> ? T(rng()) : T(rng() % 101);
    return m;
}

template <typename T> void run(const Options &opt, const char *type) {
    for (const auto &shape : opt.shapes) {
        const auto dims = split(shape, 'x');
        const size_t M = std::stoul(dims[0]), N = dims.size() > 1 ? std::stoul(dims[1]) : M,
                     K = dims.size() > 2 ? std::stoul(dims[2]) : M;
        const size_t more = opt.wider, most = std::max({M, N, K});
        const auto a = randomMatrix<T>(M * K + more * most, 1, opt.offset[0], opt.fullRange),
                   b = randomMatrix<T>(K * N + more * most, 2, opt.offset[1], opt.fullRange);
        const Matrix<T> c(M * (N + more), opt.offset[2]);
        std::memset(c.get(), 0xFF, M * (N + more) * sizeof(T));
        for (const auto &trans : opt.trans) {
            const bool ta = trans[0] == 'T', tb = trans[1] == 'T';
            const gemm_tuned::Problem<T> problem{
                M, N, K, a.get(), (ta ? M : K) + more, ta, b.get(), (tb ? K : N) + more, tb, c.get(), N + more};
            for (const auto &t : opt.threads) {
                omp_set_num_threads(std::stoi(t));
                double best = 1e30, bestCycles = 0;
                size_t calls = 1;
                for (int rep = 0; rep < opt.reps;) {
                    if (opt.cold) {
                        T sum = 0;
                        for (int pass = 0; pass < 2; ++pass) {
                            for (size_t i = 0; i < M * K; ++i)
                                sum += a[i];
                            for (size_t i = 0; i < K * N; ++i)
                                sum += b[i];
                        }
                        volatile T keep = sum;
                        (void)keep;
                        std::memset(static_cast<void *>(c.get()), 0xFF, M * (N + more) * sizeof(T));
                    }
                    const uint64_t c0 = cycleCounter.read();
                    const double t0 = now();
                    for (size_t i = 0; i < calls; ++i)
                        gemm_tuned::run(problem);
                    const double seconds = now() - t0;
                    const uint64_t cyc = cycleCounter.read() - c0;
                    if (seconds < opt.time) {
                        calls = std::max(calls + 1, size_t(1.2 * calls * opt.time / std::max(seconds, 1e-9)));
                        continue;
                    }
                    ++rep;
                    if (seconds / calls < best) {
                        best = seconds / calls;
                        bestCycles = double(cyc) / calls;
                    }
                }
                const double products = double(M) * N * K;
                std::printf("%-4s %s %zux%zux%zu %s %.6e %.2f %.2f %.1f\n", type, trans.c_str(), M, N, K, t.c_str(),
                            best, bestCycles / best * 1e-9, products / bestCycles / std::stod(t),
                            2 * products / best * 1e-9);
                std::fflush(stdout);
            }
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        const std::string key = arg.substr(0, eq), value = eq == std::string::npos ? "" : arg.substr(eq + 1);
        if (key == "--shapes")
            opt.shapes = split(value, ',');
        else if (key == "--types")
            opt.types = split(value, ',');
        else if (key == "--trans")
            opt.trans = split(value, ',');
        else if (key == "--threads")
            opt.threads = split(value, ',');
        else if (key == "--reps")
            opt.reps = std::stoi(value);
        else if (key == "--time")
            opt.time = std::stod(value);
        else if (key == "--wider")
            opt.wider = std::stoul(value);
        else if (key == "--offset") {
            const auto offsets = split(value, ',');
            for (size_t i = 0; i < 3; ++i)
                opt.offset[i] = std::stoul(offsets[std::min(i, offsets.size() - 1)]);
        } else if (key == "--cold")
            opt.cold = true;
        else if (key == "--small")
            opt.fullRange = false;
        else {
            std::fprintf(stderr, "unknown option %s\n", arg.c_str());
            return 1;
        }
    }
    for (const auto &type : opt.types) {
        if (type == "f32")
            run<float>(opt, "f32");
        else if (type == "f64")
            run<double>(opt, "f64");
#ifndef FLOATS_ONLY
        else if (type == "i8")
            run<int8_t>(opt, "i8");
        else if (type == "i32")
            run<int32_t>(opt, "i32");
        else if (type == "i64")
            run<int64_t>(opt, "i64");
#endif
        else {
            std::fprintf(stderr, "unknown type %s\n", type.c_str());
            return 1;
        }
    }
}
