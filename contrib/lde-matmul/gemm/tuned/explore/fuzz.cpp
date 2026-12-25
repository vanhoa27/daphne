// Compares the kernel with a naive reference on random shapes, row skips,
// transposes, thread counts and instruction sets. Integers cover the full value
// range. Operands end right before an unmapped page, so that reading past the
// end crashes, and the gaps between the rows of C must keep their contents.
//
//   ./run.sh fuzz [--seconds=60] [--seed=1] [--max=200] [--types=f32,i8]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <omp.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "gemm_core.hpp"

namespace {

template <typename T> class Guarded {
    char *map;
    size_t mapped;

  public:
    T *data;
    size_t size;
    explicit Guarded(size_t n) : size(n) {
        const size_t page = 4096, bytes = (n * sizeof(T) + page - 1) / page * page;
        mapped = bytes + page;
        map = static_cast<char *>(mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (map == MAP_FAILED || mprotect(map + bytes, page, PROT_NONE))
            std::abort();
        data = reinterpret_cast<T *>(map + bytes) - n;
    }
    ~Guarded() { munmap(map, mapped); }
    Guarded(const Guarded &) = delete;
};

std::mt19937_64 rng;

size_t below(size_t n) { return rng() % n; }

// Integers of one operand have at most so many bits, with their sign.
unsigned bitsPerElement = 64;

template <typename T> T randomValue() {
    if constexpr (std::is_floating_point_v<T>)
        return T(2 * (double(rng() >> 11) * 0x1p-53) - 1);
    else if (bitsPerElement < 8 * sizeof(T))
        return T(int64_t(rng()) >> (64 - bitsPerElement));
    else
        // Extremes often: they are what saturates and overflows.
        return below(4) == 0 ? (below(2) ? std::numeric_limits<T>::min() : std::numeric_limits<T>::max()) : T(rng());
}

size_t randomDim(size_t max) {
    switch (below(5)) {
    case 0:
        return 1 + below(std::min<size_t>(max, 8));
    case 1:
        return std::min(max, (size_t(1) << below(12)) + below(3)); // around powers of two
    case 2:
        return 1 + below(std::min<size_t>(max, 40));
    default:
        return 1 + below(max);
    }
}

template <typename T> bool check(size_t max, const char *type) {
    using Wide = std::conditional_t<std::is_floating_point_v<T>, double, uint64_t>;
    const size_t M = randomDim(max), N = randomDim(max), K = below(40) == 0 ? 0 : randomDim(max);
    const bool ta = below(2), tb = below(2);
    auto skip = [](size_t width) { return width + (below(2) ? 0 : below(3) ? below(20) : below(600)); };
    const size_t rowsA = ta ? K : M, colsA = ta ? M : K, rowsB = tb ? N : K, colsB = tb ? K : N;
    const size_t lda = skip(colsA), ldb = skip(colsB), ldc = skip(N);
    auto extent = [](size_t rows, size_t cols, size_t ld) { return rows && cols ? (rows - 1) * ld + cols : 0; };

    // There is a path for integers of up to 16 bits.
    const bool small = below(4) == 0;
    const auto randomBits = [&] { return small ? 1 + unsigned(below(17)) : 64; };

    Guarded<T> a(extent(rowsA, colsA, lda)), b(extent(rowsB, colsB, ldb)), c(extent(M, N, ldc));
    bitsPerElement = randomBits();
    for (size_t i = 0; i < a.size; ++i)
        a.data[i] = randomValue<T>();
    bitsPerElement = randomBits();
    for (size_t i = 0; i < b.size; ++i)
        b.data[i] = randomValue<T>();
    std::memset(c.data, 0xA5, c.size * sizeof(T));
    T filler;
    std::memset(&filler, 0xA5, sizeof filler);

    // More threads than cores are fine: this is about the grids they form.
    const int threads = below(3) ? 1 : 1 + int(below(24));
    omp_set_num_threads(threads);
    const gemm_tuned::Problem<T> problem{M, N, K, a.data, lda, ta, b.data, ldb, tb, c.data, ldc};
    if (below(8)) {
        gemm_tuned::run(problem);
    } else {
        // Inside another parallel region, OpenMP grants a single thread, whatever
        // the kernel asks for.
#pragma omp parallel num_threads(2)
#pragma omp single
        gemm_tuned::run(problem);
    }

    std::vector<Wide> row(N), mag(N);
    for (size_t i = 0; i < M; ++i) {
        std::fill(row.begin(), row.end(), Wide(0));
        std::fill(mag.begin(), mag.end(), Wide(0));
        for (size_t p = 0; p < K; ++p) {
            const Wide x = Wide(ta ? a.data[p * lda + i] : a.data[i * lda + p]);
            for (size_t j = 0; j < N; ++j) {
                const Wide y = Wide(tb ? b.data[j * ldb + p] : b.data[p * ldb + j]);
                row[j] += x * y;
                if constexpr (std::is_floating_point_v<T>)
                    mag[j] += std::abs(x * y);
            }
        }
        for (size_t j = 0; j < (i + 1 < M ? ldc : N); ++j) {
            const T got = c.data[i * ldc + j];
            bool ok;
            if (j >= N)
                ok = std::memcmp(&got, &filler, sizeof got) == 0;
            else if constexpr (std::is_floating_point_v<T>)
                ok = std::abs(double(got) - row[j]) <= 2 * (K + 2) * std::numeric_limits<T>::epsilon() * mag[j];
            else
                ok = got == T(row[j]);
            if (!ok) {
                std::printf("WRONG %s M=%zu N=%zu K=%zu ta=%d tb=%d lda=%zu ldb=%zu ldc=%zu threads=%d at [%zu, %zu]: "
                            "%.17g instead of %.17g%s\n",
                            type, M, N, K, ta, tb, lda, ldb, ldc, threads, i, j, double(got),
                            j < N ? double(T(row[j])) : 0.0, j < N ? "" : " (gap overwritten)");
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    double seconds = 60;
    size_t max = 200;
    uint64_t seed = 1;
    std::string types = "f32,f64,i8,i32,i64,u8,u32,u64";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const std::string value = arg.substr(arg.find('=') + 1);
        if (arg.starts_with("--seconds="))
            seconds = std::stod(value);
        else if (arg.starts_with("--seed="))
            seed = std::stoull(value);
        else if (arg.starts_with("--max="))
            max = std::stoull(value);
        else if (arg.starts_with("--types="))
            types = value;
        else
            return std::fprintf(stderr, "unknown option %s\n", arg.c_str()), 1;
    }
    struct Type {
        const char *name;
        bool (*check)(size_t, const char *);
    };
    std::vector<Type> selected;
    for (const Type &t : {Type{"f32", check<float>}, Type{"f64", check<double>},
#ifndef FLOATS_ONLY
                          Type{"i8", check<int8_t>}, Type{"i32", check<int32_t>}, Type{"i64", check<int64_t>},
                          Type{"u8", check<uint8_t>}, Type{"u32", check<uint32_t>}, Type{"u64", check<uint64_t>}
#endif
         })
        if (("," + types + ",").find("," + std::string(t.name) + ",") != std::string::npos)
            selected.push_back(t);

    const auto start = std::chrono::steady_clock::now();
    size_t cases = 0, wrong = 0;
    for (; std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds; ++cases) {
        // One seed per case, so that a failure can be repeated alone.
        rng.seed(seed * 1000003 + cases);
        const Type &t = selected[cases % selected.size()];
        if (!t.check(max, t.name)) {
            std::printf("  case %zu of seed %lu\n", cases, seed);
            if (++wrong == 10)
                break;
        }
    }
    std::printf("%zu cases, %zu wrong\n", cases, wrong);
    return wrong != 0;
}
