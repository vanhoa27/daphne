#include <Eigen/Dense>
#include <Eigen/src/Core/util/Constants.h>
#include <benchmark/benchmark.h>
#include <cblas.h>
#include <cstdlib>
#include <format>
#include <gemm.hpp>
#include <gemm/tuned/gemm.hpp>
#include <runtime/local/datastructures/DenseMatrix.h>

#define INSTANTIATE_BENCH_ALL_TYPES(FUNC)                                                                              \
    INSTANTIATE_BENCH(int8_t, FUNC)                                                                                    \
    INSTANTIATE_BENCH(int32_t, FUNC)                                                                                   \
    INSTANTIATE_BENCH(int64_t, FUNC)                                                                                   \
    INSTANTIATE_BENCH(uint8_t, FUNC)                                                                                   \
    INSTANTIATE_BENCH(uint32_t, FUNC)                                                                                  \
    INSTANTIATE_BENCH(uint64_t, FUNC)                                                                                  \
    INSTANTIATE_BENCH(float, FUNC)                                                                                     \
    INSTANTIATE_BENCH(double, FUNC)

#define INSTANTIATE_BENCH(TYPE, FUNC)                                                                                  \
    BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, FUNC##__##TYPE, TYPE)(benchmark::State & st) {                            \
        for (auto _ : st) {                                                                                            \
            FUNC<TYPE>(this->res, this->lhs, this->rhs);                                                               \
        }                                                                                                              \
    }                                                                                                                  \
    BENCHMARK_REGISTER_F(GemmFixture, FUNC##__##TYPE)->Repetitions(10)->MinWarmUpTime(10.0);

// The BLIS drivers take the transpose case as template arguments. TRANS keeps
// it in the benchmark name, so the name stays the series key in the results.
#define INSTANTIATE_BENCH_TRANS_ALL_TYPES(FUNC, TRANS, TA, TB)                                                         \
    INSTANTIATE_BENCH_TRANS(int8_t, FUNC, TRANS, TA, TB)                                                               \
    INSTANTIATE_BENCH_TRANS(int32_t, FUNC, TRANS, TA, TB)                                                              \
    INSTANTIATE_BENCH_TRANS(int64_t, FUNC, TRANS, TA, TB)                                                              \
    INSTANTIATE_BENCH_TRANS(uint8_t, FUNC, TRANS, TA, TB)                                                              \
    INSTANTIATE_BENCH_TRANS(uint32_t, FUNC, TRANS, TA, TB)                                                             \
    INSTANTIATE_BENCH_TRANS(uint64_t, FUNC, TRANS, TA, TB)                                                             \
    INSTANTIATE_BENCH_TRANS(float, FUNC, TRANS, TA, TB)                                                                \
    INSTANTIATE_BENCH_TRANS(double, FUNC, TRANS, TA, TB)

#define INSTANTIATE_BENCH_TRANS(TYPE, FUNC, TRANS, TA, TB)                                                             \
    BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, FUNC##_##TRANS##__##TYPE, TYPE)(benchmark::State & st) {                  \
        for (auto _ : st) {                                                                                            \
            FUNC<TYPE, TA, TB>(this->res, this->lhs, this->rhs);                                                       \
        }                                                                                                              \
    }                                                                                                                  \
    BENCHMARK_REGISTER_F(GemmFixture, FUNC##_##TRANS##__##TYPE)->Repetitions(10)->MinWarmUpTime(10.0);

#define INSTANTIATE_BENCH_TUNED_ALL_TYPES(TRANS, TA, TB)                                                               \
    INSTANTIATE_BENCH_TUNED(int8_t, TRANS, TA, TB)                                                                     \
    INSTANTIATE_BENCH_TUNED(int32_t, TRANS, TA, TB)                                                                    \
    INSTANTIATE_BENCH_TUNED(int64_t, TRANS, TA, TB)                                                                    \
    INSTANTIATE_BENCH_TUNED(uint8_t, TRANS, TA, TB)                                                                    \
    INSTANTIATE_BENCH_TUNED(uint32_t, TRANS, TA, TB)                                                                   \
    INSTANTIATE_BENCH_TUNED(uint64_t, TRANS, TA, TB)                                                                   \
    INSTANTIATE_BENCH_TUNED(float, TRANS, TA, TB)                                                                      \
    INSTANTIATE_BENCH_TUNED(double, TRANS, TA, TB)

// Calls the entry point DAPHNE runs, so the row measures the exported kernel.
#define INSTANTIATE_BENCH_TUNED(TYPE, TRANS, TA, TB)                                                                   \
    BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, gemm_tuned_##TRANS##__##TYPE, TYPE)(benchmark::State & st) {              \
        for (auto _ : st) {                                                                                            \
            gemm_tuned::gemm<TYPE>(this->res, this->lhs, this->rhs, TA, TB);                                           \
        }                                                                                                              \
    }                                                                                                                  \
    BENCHMARK_REGISTER_F(GemmFixture, gemm_tuned_##TRANS##__##TYPE)->Repetitions(10)->MinWarmUpTime(10.0);

#ifndef LHS_ROWS
#define LHS_ROWS 1024
#endif

#ifndef RHS_COLS
#define RHS_COLS 1024
#endif

// Google Benchmark constructs every registered fixture up front and keeps it
// for the whole run, so matrices allocated as members would be resident for
// every benchmark at once. Allocating in SetUp and freeing in TearDown keeps
// only the running benchmark's matrices alive.
template <typename VT> class GemmFixture : public benchmark::Fixture {
  public:
    DenseMatrix<VT> *res = nullptr;
    DenseMatrix<VT> *lhs = nullptr;
    DenseMatrix<VT> *rhs = nullptr;

    void SetUp(::benchmark::State &state) override {
        res = DataObjectFactory::create<DenseMatrix<VT>>(LHS_ROWS, RHS_COLS, false);
        lhs = DataObjectFactory::create<DenseMatrix<VT>>(LHS_ROWS, RHS_COLS, false);
        rhs = DataObjectFactory::create<DenseMatrix<VT>>(LHS_ROWS, RHS_COLS, false);

        auto lhs_values = lhs->getValues();
        auto rhs_values = rhs->getValues();

        auto lhs_skip = lhs->getRowSkip();
        auto rhs_skip = rhs->getRowSkip();

        for (size_t rows{0}; rows < LHS_ROWS; ++rows) {
            for (size_t cols{0}; cols < RHS_COLS; ++cols) {
                lhs_values[rows * lhs_skip + cols] = rand() % 101;
                rhs_values[rows * rhs_skip + cols] = rand() % 101;
            }
        }

        const char *slurm_jobid = std::getenv("SLURM_JOBID");
        state.SetLabel(slurm_jobid != nullptr ? std::format("matrix:{}:{};job={}", LHS_ROWS, RHS_COLS, slurm_jobid)
                                              : std::format("matrix:{}:{}", LHS_ROWS, RHS_COLS));
    }

    void TearDown(::benchmark::State &state) override {
        DataObjectFactory::destroy(res, lhs, rhs);
        res = lhs = rhs = nullptr;
    }
};

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_NN__float, float)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_NN__float)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_NN__double, double)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_NN__double)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_NT__float, float)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_NT__float)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_NT__double, double)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_NT__double)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_TN__float, float)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_TN__float)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_TN__double, double)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_TN__double)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_TT__float, float)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_TT__float)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemm_TT__double, double)(benchmark::State &st) {
    for (auto _ : st) {

        auto lda = lhs->getRowSkip();
        auto ldb = rhs->getRowSkip();
        auto ldc = res->getRowSkip();
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasTrans, this->lhs->getNumRows(), this->rhs->getNumCols(),
                    this->lhs->getNumCols(), 1.0f, lhs->getValues(), lda, rhs->getValues(), ldb, 0.0f, res->getValues(),
                    ldc);
    }
}
BENCHMARK_REGISTER_F(GemmFixture, openblas_gemm_TT__double)->Repetitions(10)->MinWarmUpTime(10.0);

INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_NN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_simd_NN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_unrolled_NN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_reordered_NN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_ktiled_NN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_tiled_omp_NN)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_per_thread, NN, false, false)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_shared, NN, false, false)
INSTANTIATE_BENCH_TUNED_ALL_TYPES(NN, false, false)

INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_NT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_simd_NT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_unrolled_NT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_reordered_NT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_ktiled_NT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_tiled_omp_NT)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_per_thread, NT, false, true)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_shared, NT, false, true)
INSTANTIATE_BENCH_TUNED_ALL_TYPES(NT, false, true)

INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_TN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_reordered_TN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_simd_TN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_unrolled_TN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_ktiled_TN)
INSTANTIATE_BENCH_ALL_TYPES(gemm_tiled_omp_TN)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_per_thread, TN, true, false)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_shared, TN, true, false)
INSTANTIATE_BENCH_TUNED_ALL_TYPES(TN, true, false)

INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_TT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_reordered_TT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_naive_simd_TT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_unrolled_TT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_ktiled_TT)
INSTANTIATE_BENCH_ALL_TYPES(gemm_tiled_omp_TT)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_per_thread, TT, true, true)
INSTANTIATE_BENCH_TRANS_ALL_TYPES(gemm_blis_lhs_shared, TT, true, true)
INSTANTIATE_BENCH_TUNED_ALL_TYPES(TT, true, true)

BENCHMARK_MAIN();
