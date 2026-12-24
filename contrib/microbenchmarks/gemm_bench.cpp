#include <benchmark/benchmark.h>
#include <cblas.h>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <format>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <omp.h>
#include <optional>
#include <random>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "eigen_gemm.hpp"

// Defaults for --gemm_shapes, so builds that fix the size through CMake
// (contrib/bench/scripts/build-bench.sh) keep working.
#ifndef LHS_ROWS
#define LHS_ROWS 1024
#endif

#ifndef RHS_COLS
#define RHS_COLS 1024
#endif

#define GEMM_FOR_INTEGER_TYPES(X)                                                                                      \
    X(int8_t)                                                                                                          \
    X(int32_t)                                                                                                         \
    X(int64_t)                                                                                                         \
    X(uint8_t)                                                                                                         \
    X(uint32_t)                                                                                                        \
    X(uint64_t)

#define GEMM_FOR_ALL_TYPES(X)                                                                                          \
    GEMM_FOR_INTEGER_TYPES(X)                                                                                          \
    X(float)                                                                                                           \
    X(double)

// Every kernel under contrib/lde-matmul, in the order they are run. The tuned
// one directly follows the variant it started from, so that slow drift of the
// machine hits both alike.
#define GEMM_FOR_ALL_KERNELS(X, VT)                                                                                    \
    X(naive, VT)                                                                                                       \
    X(naive_simd, VT)                                                                                                  \
    X(unrolled, VT)                                                                                                    \
    X(reordered, VT)                                                                                                   \
    X(ktiled, VT)                                                                                                      \
    X(tiled_omp, VT)                                                                                                   \
    X(blis_lhs_shared, VT)                                                                                             \
    X(blis_lhs_per_thread, VT)                                                                                         \
    X(tuned, VT)

// They are timed through the libraries DAPHNE loads and the tests check, never
// through their headers. Compiled into this file, the machine code of a kernel
// changes with unrelated edits here: that alone made the baseline's float
// kernel 18% faster once.
#define DECLARE_KERNEL(KERNEL, VT)                                                                                     \
    void gemm_##KERNEL##__DenseMatrix_##VT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs,                          \
                                           const DenseMatrix<VT> *rhs, bool transa, bool transb, int kId,              \
                                           DaphneContext *ctx);
#define DECLARE_KERNELS(VT) GEMM_FOR_ALL_KERNELS(DECLARE_KERNEL, VT)
#define DECLARE_EIGEN_AVX512(VT)                                                                                       \
    void eigen_avx512_gemm_##VT(size_t M, size_t N, size_t K, VT *a, size_t lda, bool transA, VT *b, size_t ldb,       \
                                bool transB, VT *c, size_t ldc);
extern "C" {
GEMM_FOR_ALL_TYPES(DECLARE_KERNELS)
GEMM_FOR_INTEGER_TYPES(DECLARE_EIGEN_AVX512)
}

namespace {

// op(A) is M x K, op(B) is K x N, the result is M x N.
struct Shape {
    size_t M, N, K;
    bool operator==(const Shape &) const = default;
};

struct Trans {
    const char *name;
    bool a, b;
};
constexpr Trans TRANS_CASES[] = {{"NN", false, false}, {"NT", false, true}, {"TN", true, false}, {"TT", true, true}};

template <typename VT> using KernelFn = std::function<void(DenseMatrix<VT> *&, DenseMatrix<VT> *, DenseMatrix<VT> *)>;

DaphneContext *daphneContext() {
    static DaphneUserConfig config{};
    static DaphneContext ctx(config, KernelDispatchMapping::instance(), Statistics::instance(),
                             PropertyLogger::instance(), StringRefCounter::instance());
    return &ctx;
}

template <typename VT> struct DaphneKernel {
    const char *series;
    void (*fn)(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, bool transa, bool transb,
               int kId, DaphneContext *ctx);
};

template <typename VT> std::vector<DaphneKernel<VT>> daphneKernels();
#define KERNEL_ENTRY(KERNEL, VT) {"gemm_" #KERNEL, gemm_##KERNEL##__DenseMatrix_##VT},
#define DEFINE_KERNEL_LIST(VT)                                                                                         \
    template <> std::vector<DaphneKernel<VT>> daphneKernels<VT>() { return {GEMM_FOR_ALL_KERNELS(KERNEL_ENTRY, VT)}; }
GEMM_FOR_ALL_TYPES(DEFINE_KERNEL_LIST)

template <typename VT> KernelFn<VT> openblasKernel(Trans trans) {
    return [trans](DenseMatrix<VT> *&res, DenseMatrix<VT> *lhs, DenseMatrix<VT> *rhs) {
        const auto ta = trans.a ? CblasTrans : CblasNoTrans;
        const auto tb = trans.b ? CblasTrans : CblasNoTrans;
        const size_t K = trans.a ? lhs->getNumRows() : lhs->getNumCols();
        if constexpr (std::is_same_v<VT, float>)
            cblas_sgemm(CblasRowMajor, ta, tb, res->getNumRows(), res->getNumCols(), K, 1.0f, lhs->getValues(),
                        lhs->getRowSkip(), rhs->getValues(), rhs->getRowSkip(), 0.0f, res->getValues(),
                        res->getRowSkip());
        else
            cblas_dgemm(CblasRowMajor, ta, tb, res->getNumRows(), res->getNumCols(), K, 1.0, lhs->getValues(),
                        lhs->getRowSkip(), rhs->getValues(), rhs->getRowSkip(), 0.0, res->getValues(),
                        res->getRowSkip());
    };
}

template <typename VT>
using EigenGemmFn = void (*)(size_t M, size_t N, size_t K, VT *a, size_t lda, bool transA, VT *b, size_t ldb,
                             bool transB, VT *c, size_t ldc);

template <typename VT> KernelFn<VT> eigenKernel(Trans trans, EigenGemmFn<VT> gemm) {
    return [trans, gemm](DenseMatrix<VT> *&res, DenseMatrix<VT> *lhs, DenseMatrix<VT> *rhs) {
        const size_t K = trans.a ? lhs->getNumRows() : lhs->getNumCols();
        gemm(res->getNumRows(), res->getNumCols(), K, lhs->getValues(), lhs->getRowSkip(), trans.a, rhs->getValues(),
             rhs->getRowSkip(), trans.b, res->getValues(), res->getRowSkip());
    };
}

template <typename VT> EigenGemmFn<VT> eigenAvx512Gemm() { return nullptr; }
#define DEFINE_EIGEN_AVX512(VT)                                                                                        \
    template <> EigenGemmFn<VT> eigenAvx512Gemm<VT>() { return eigen_avx512_gemm_##VT; }
GEMM_FOR_INTEGER_TYPES(DEFINE_EIGEN_AVX512)

// Optional libraries that export the same cblas_* names as the OpenBLAS DAPHNE
// links. Each is loaded at run time into its own symbol scope, if its variable
// names the shared library.
struct RuntimeBlas {
    const char *series;
    const char *pathVariable;
};
constexpr RuntimeBlas RUNTIME_BLAS[] = {{"openblas_avx512_gemm", "GEMM_OPENBLAS_AVX512_LIB"},
                                        {"mkl_gemm", "GEMM_MKL_LIB"}};

// Both must be builds with 32-bit integers.
template <typename VT>
using CblasGemmFn = void (*)(int layout, int transA, int transB, int M, int N, int K, VT alpha, const VT *a, int lda,
                             const VT *b, int ldb, VT beta, VT *c, int ldc);

// nullptr if the library is not configured.
template <typename VT> CblasGemmFn<VT> loadGemm(const RuntimeBlas &blas) {
    const char *path = std::getenv(blas.pathVariable);
    if (!path)
        return nullptr;
    // Read when MKL initialises: the OpenMP runtime of every other kernel here,
    // and 32-bit integers.
    setenv("MKL_THREADING_LAYER", "GNU", 1);
    setenv("MKL_INTERFACE_LAYER", "LP64", 1);
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    if (!library)
        throw std::runtime_error(std::format("cannot load {}: {}", blas.pathVariable, dlerror()));
    // Otherwise MKL may use fewer threads than the benchmark name claims.
    if (void *setDynamic = dlsym(library, "MKL_Set_Dynamic"))
        reinterpret_cast<void (*)(int)>(setDynamic)(0);
    const char *name = std::is_same_v<VT, float> ? "cblas_sgemm" : "cblas_dgemm";
    void *gemm = dlsym(library, name);
    if (!gemm)
        throw std::runtime_error(std::format("{} has no {}", blas.pathVariable, name));
    return reinterpret_cast<CblasGemmFn<VT>>(gemm);
}

template <typename VT> KernelFn<VT> runtimeBlasKernel(Trans trans, CblasGemmFn<VT> gemm) {
    return [trans, gemm](DenseMatrix<VT> *&res, DenseMatrix<VT> *lhs, DenseMatrix<VT> *rhs) {
        const size_t K = trans.a ? lhs->getNumRows() : lhs->getNumCols();
        gemm(CblasRowMajor, trans.a ? CblasTrans : CblasNoTrans, trans.b ? CblasTrans : CblasNoTrans, res->getNumRows(),
             res->getNumCols(), K, VT(1), lhs->getValues(), lhs->getRowSkip(), rhs->getValues(), rhs->getRowSkip(),
             VT(0), res->getValues(), res->getRowSkip());
    };
}

// Whether integer operands come from the full range of their type, or only from
// 0..100. A kernel may be faster if it finds that nothing can overflow, so the
// speed on small values says little about integers in general.
bool smallIntegers = false;

struct OperandsBase {
    virtual ~OperandsBase() = default;
};

// At most one operand set is alive. Consecutive benchmarks on the same shape
// share it, so kernels are compared on identical data in identical pages, and
// large shapes are not regenerated for every repetition.
std::unique_ptr<OperandsBase> liveOperands;

template <typename VT> struct Operands final : OperandsBase {
    const Shape shape;
    const Trans trans;
    DenseMatrix<VT> *lhs, *rhs, *res;

    Operands(Shape s, Trans t) : shape(s), trans(t) {
        lhs = t.a ? make(s.K, s.M) : make(s.M, s.K);
        rhs = t.b ? make(s.N, s.K) : make(s.K, s.N);
        res = make(s.M, s.N);
        fill(lhs, 1);
        fill(rhs, 2);
    }
    ~Operands() override { DataObjectFactory::destroy(lhs, rhs, res); }

    static Operands &get(Shape s, Trans t) {
        auto *live = dynamic_cast<Operands *>(liveOperands.get());
        if (!live || live->shape != s || live->trans.a != t.a || live->trans.b != t.b) {
            liveOperands.reset();
            liveOperands = std::make_unique<Operands>(s, t);
            live = static_cast<Operands *>(liveOperands.get());
        }
        return *live;
    }

    // The result buffer is reused across kernels. Without this a kernel that
    // writes nothing would pass on its predecessor's correct result, and one
    // that accumulates onto the old contents would go unnoticed on zeroes.
    // All-ones bytes are NaN for the float types.
    void poisonResult() { std::memset(res->getValues(), 0xFF, res->getNumRows() * res->getRowSkip() * sizeof(VT)); }

    // Freivalds: compare res * x with op(A) * (op(B) * x) for a random x, which
    // costs O(n^2) and so can run at every timed shape and thread count. It is
    // a net under the exact element-wise tests, not a replacement for them.
    bool resultIsCorrect() const {
        // Unsigned arithmetic wraps like the kernels must, without the UB.
        using Acc = std::conditional_t<std::is_floating_point_v<VT>, double, uint64_t>;
        const size_t M = shape.M, N = shape.N, K = shape.K;
        std::mt19937_64 rng(3);
        std::vector<Acc> x(N), bx(K, 0), abx(M, 0);
        for (auto &v : x)
            // Positive for floats: no cancellation, so the bound below stays tight.
            v = std::is_floating_point_v<VT> ? Acc(0.5 + double(rng() >> 11) * 0x1p-53) : Acc(rng());

        multiply(rhs, trans.b, x, bx);
        multiply(lhs, trans.a, bx, abx);
        for (size_t i = 0; i < M; ++i) {
            const VT *row = res->getValues() + i * res->getRowSkip();
            Acc cx = 0;
            for (size_t j = 0; j < N; ++j)
                cx += Acc(row[j]) * x[j];
            if constexpr (std::is_floating_point_v<VT>) {
                // Operands and x are non-negative, so abx is also the |A||B||x|
                // of the standard K * eps error bound. Negated to catch NaN.
                const double kernelError = double(K + 2) * std::numeric_limits<VT>::epsilon();
                // This check sums up to N and K terms itself, in double. For a
                // double kernel with a small K, that is the larger part.
                const double checkError = double(2 * N + K) * std::numeric_limits<double>::epsilon();
                if (!(std::abs(cx - abx[i]) <= (kernelError + checkError) * abx[i]))
                    return false;
            } else if (VT(cx) != VT(abx[i])) {
                return false;
            }
        }
        return true;
    }

  private:
    static DenseMatrix<VT> *make(size_t rows, size_t cols) {
        return DataObjectFactory::create<DenseMatrix<VT>>(rows, cols, false);
    }

    static void fill(DenseMatrix<VT> *m, uint64_t seed) {
        std::mt19937_64 rng(seed);
        const size_t n = m->getNumRows() * m->getRowSkip();
        VT *values = m->getValues();
        const bool small = std::is_floating_point_v<VT> || smallIntegers;
        for (size_t i = 0; i < n; ++i)
            values[i] = VT(small ? rng() % 101 : rng());
    }

    // y = op(m) * x, walking m row by row in both cases.
    template <typename Acc>
    static void multiply(const DenseMatrix<VT> *m, bool trans, const std::vector<Acc> &x, std::vector<Acc> &y) {
        for (size_t r = 0; r < m->getNumRows(); ++r) {
            const VT *row = m->getValues() + r * m->getRowSkip();
            for (size_t c = 0; c < m->getNumCols(); ++c)
                trans ? y[c] += Acc(row[c]) * x[r] : y[r] += Acc(row[c]) * x[c];
        }
    }
};

template <typename VT>
void runGemm(benchmark::State &state, const KernelFn<VT> &kernel, Shape shape, Trans trans, int threads) {
    auto &ops = Operands<VT>::get(shape, trans);
    ops.poisonResult();
    // OpenBLAS (OpenMP build) and Eigen both follow the OpenMP setting.
    omp_set_num_threads(threads);

    for (auto _ : state)
        kernel(ops.res, ops.lhs, ops.rhs);

    if (!ops.resultIsCorrect()) {
        state.SkipWithError("wrong result");
        return;
    }

    // One multiply plus one add per inner step; integer kernels are counted the
    // same way so all value types share an axis.
    state.counters["flops"] =
        benchmark::Counter(2.0 * shape.M * shape.N * shape.K, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["M"] = shape.M;
    state.counters["N"] = shape.N;
    state.counters["K"] = shape.K;
    state.counters["omp_threads"] = threads;

    const char *slurmJob = std::getenv("SLURM_JOBID");
    state.SetLabel(slurmJob ? std::format("matrix:{}:{};job={}", shape.M, shape.N, slurmJob)
                            : std::format("matrix:{}:{}", shape.M, shape.N));
}

template <typename VT>
void registerType(const char *typeName, const std::vector<Shape> &shapes, const std::vector<int> &threadCounts) {
    for (const Shape &shape : shapes)
        for (const Trans &trans : TRANS_CASES)
            for (int threads : threadCounts) {
                // The part up to the type is the series key in stored results.
                auto add = [&](std::string series, KernelFn<VT> kernel) {
                    benchmark::RegisterBenchmark(
                        std::format("GemmFixture<{}>/{}_{}__{}/M:{}/N:{}/K:{}/omp_threads:{}", typeName, series,
                                    trans.name, typeName, shape.M, shape.N, shape.K, threads),
                        [=](benchmark::State &state) { runGemm<VT>(state, kernel, shape, trans, threads); })
                        // Rates and iteration counts would otherwise use the CPU
                        // time of the main thread alone.
                        ->UseRealTime();
                };

                if constexpr (std::is_floating_point_v<VT>) {
                    add("openblas_gemm", openblasKernel<VT>(trans));
                    for (const auto &blas : RUNTIME_BLAS)
                        if (const auto gemm = loadGemm<VT>(blas))
                            add(blas.series, runtimeBlasKernel<VT>(trans, gemm));
                } else {
                    // Same flags as the baseline kernels, then the widest build
                    // this CPU can run.
                    add("eigen_gemm", eigenKernel<VT>(trans, eigenGemm<VT>));
                    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl"))
                        add("eigen_avx512_gemm", eigenKernel<VT>(trans, eigenAvx512Gemm<VT>()));
                }
                for (const auto &kernel : daphneKernels<VT>())
                    add(kernel.series, [fn = kernel.fn, trans](auto *&res, auto *lhs, auto *rhs) {
                        fn(res, lhs, rhs, trans.a, trans.b, 0, daphneContext());
                    });
            }
}

std::vector<std::string_view> split(std::string_view s, char sep) {
    std::vector<std::string_view> parts;
    for (size_t pos; (pos = s.find(sep)) != std::string_view::npos; s.remove_prefix(pos + 1))
        parts.push_back(s.substr(0, pos));
    parts.push_back(s);
    return parts;
}

size_t parsePositive(std::string_view s) {
    size_t value = 0;
    const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (err != std::errc() || end != s.data() + s.size() || value == 0)
        throw std::invalid_argument(std::format("not a positive number: '{}'", s));
    return value;
}

Shape parseShape(std::string_view s) {
    const auto dims = split(s, 'x');
    if (dims.size() == 1) {
        const size_t n = parsePositive(dims[0]);
        return {n, n, n};
    }
    if (dims.size() != 3)
        throw std::invalid_argument(std::format("shape must be n or MxNxK: '{}'", s));
    return {parsePositive(dims[0]), parsePositive(dims[1]), parsePositive(dims[2])};
}

// Removes --<name>=<value> from args and returns the value.
std::optional<std::string> takeFlag(std::vector<std::string> &args, std::string_view name) {
    const std::string prefix = std::format("--{}=", name);
    std::optional<std::string> value;
    std::erase_if(args, [&](const std::string &arg) {
        if (!arg.starts_with(prefix))
            return false;
        value = arg.substr(prefix.size());
        return true;
    });
    return value;
}

} // namespace

int main(int argc, char **argv) {
    std::vector<std::string> args(argv + 1, argv + argc);

    std::vector<Shape> shapes;
    std::vector<int> threadCounts;
    try {
        const auto shapesFlag = takeFlag(args, "gemm_shapes");
        if (shapesFlag)
            for (auto s : split(*shapesFlag, ','))
                shapes.push_back(parseShape(s));
        else
            shapes.push_back({LHS_ROWS, RHS_COLS, RHS_COLS});

        const auto threadsFlag = takeFlag(args, "gemm_threads");
        if (threadsFlag)
            for (auto t : split(*threadsFlag, ','))
                threadCounts.push_back(static_cast<int>(parsePositive(t)));
        else
            threadCounts.push_back(omp_get_max_threads());

        const auto integersFlag = takeFlag(args, "gemm_integers").value_or("full");
        if (integersFlag != "full" && integersFlag != "small")
            throw std::invalid_argument("--gemm_integers must be full or small");
        smallIntegers = integersFlag == "small";
        benchmark::AddCustomContext("gemm_integers", integersFlag);
    } catch (const std::exception &e) {
        std::cerr << "gemm_bench: " << e.what() << '\n';
        return 1;
    }

    // Defaults go first so that the same flag on the command line overrides them.
    args.insert(args.begin(), {argv[0], "--benchmark_repetitions=10", "--benchmark_min_warmup_time=10"});
    std::vector<char *> benchArgv;
    for (auto &arg : args)
        benchArgv.push_back(arg.data());
    int benchArgc = static_cast<int>(benchArgv.size());

    // The kernels must get the threads the benchmark name claims.
    omp_set_dynamic(0);

    try {
#define REGISTER_TYPE(VT) registerType<VT>(#VT, shapes, threadCounts);
        GEMM_FOR_ALL_TYPES(REGISTER_TYPE)
    } catch (const std::exception &e) {
        std::cerr << "gemm_bench: " << e.what() << '\n';
        return 1;
    }

    benchmark::Initialize(&benchArgc, benchArgv.data());
    if (benchmark::ReportUnrecognizedArguments(benchArgc, benchArgv.data()))
        return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    liveOperands.reset();
}
