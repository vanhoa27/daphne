#include <Eigen/Dense>
#include <Eigen/src/Core/util/Constants.h>
#include <benchmark/benchmark.h>
#include <cblas.h>
#include <cstdlib>
#include <gemv.hpp>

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
    BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, FUNC##__##TYPE, TYPE)(benchmark::State & st) {                            \
        for (auto _ : st) {                                                                                            \
            FUNC<TYPE>(this->res, this->mat, this->vec);                                                               \
        }                                                                                                              \
    }                                                                                                                  \
    BENCHMARK_REGISTER_F(GemvFixture, FUNC##__##TYPE)->Repetitions(10)->MinWarmUpTime(10.0);

#define INSTANTIATE_EIGEN_GEMV(TYPE)                                                                                   \
    BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, eigen__##TYPE, TYPE)(benchmark::State & st) {                             \
        for (auto _ : st) {                                                                                            \
            auto m = this->mat->getNumRows();                                                                          \
            auto n = this->mat->getNumCols();                                                                          \
            auto lda = this->mat->getRowSkip();                                                                        \
            auto incx = this->vec->getRowSkip();                                                                       \
            auto incy = this->res->getRowSkip();                                                                       \
            const auto A = this->mat->getValues();                                                                     \
            const auto x = this->vec->getValues();                                                                     \
            auto y = this->res->getValues();                                                                           \
            auto e_A = Eigen::Matrix<TYPE, Eigen::Dynamic, Eigen::Dynamic>::Map(                                       \
                           A, m, n, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, lda))                             \
                           .transpose();                                                                               \
            auto e_x = Eigen::Matrix<TYPE, Eigen::Dynamic, Eigen::Dynamic>::Map(                                       \
                x, m, 1, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, incx));                                      \
            auto e_y = Eigen::Matrix<TYPE, Eigen::Dynamic, Eigen::Dynamic>::Map(                                       \
                y, n, 1, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, incy));                                      \
            e_y.noalias() = e_A * e_x;                                                                                 \
        }                                                                                                              \
    }                                                                                                                  \
    BENCHMARK_REGISTER_F(GemvFixture, eigen__##TYPE)->Repetitions(10)->MinWarmUpTime(10.0);

#ifndef VEC_ROWS
#define VEC_ROWS 8192
#endif
#ifndef MAT_COLS
#define MAT_COLS 8192
#endif

template <typename VT> class GemvFixture : public benchmark::Fixture {
  public:
    DenseMatrix<VT> *res = DataObjectFactory::create<DenseMatrix<VT>>(VEC_ROWS, 1, true);
    DenseMatrix<VT> *mat = DataObjectFactory::create<DenseMatrix<VT>>(VEC_ROWS, MAT_COLS, true);
    DenseMatrix<VT> *vec = DataObjectFactory::create<DenseMatrix<VT>>(VEC_ROWS, 1, true);

    void SetUp(::benchmark::State &state) override {
        auto vec_values = vec->getValues();
        auto res_skip = res->getRowSkip();

        auto mat_values = mat->getValues();
        auto mat_skip = res->getRowSkip();

        // seed randomly generated by a dice roll
        srand(4);

        // we only generate numbers between 0 and 100
        for (size_t rows{0}; rows < VEC_ROWS; ++rows) {
            vec_values[rows * res_skip] = rand() % 101;
            for (size_t mat_cols{0}; mat_cols < MAT_COLS; ++mat_cols) {
                mat_values[rows * mat_skip + mat_cols] = rand() % 101;
            }
        }

        std::string label;
        const char *slurm_jobid = std::getenv("SLURM_JOBID");
        if (slurm_jobid != nullptr) {
            label = std::format("matrix:{}:{};vector:{}:1;job:{}:0", VEC_ROWS, MAT_COLS, VEC_ROWS, slurm_jobid);
        } else {
            label = std::format("matrix:{}:{};vector:{}:1", VEC_ROWS, MAT_COLS, VEC_ROWS);
        }
        state.SetLabel(label);
    }
    void TearDown(::benchmark::State &state) override {}
};

// baseline
BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, openblas_gemv__float, float)(benchmark::State &st) {
    for (auto _ : st) {
        cblas_sgemv(CblasRowMajor, CblasTrans, this->mat->getNumRows(), this->mat->getNumCols(), 1.0,
                    this->mat->getValues(), this->mat->getRowSkip(), this->vec->getValues(), this->vec->getRowSkip(),
                    0.0, this->res->getValues(), this->res->getRowSkip());
    }
}
BENCHMARK_REGISTER_F(GemvFixture, openblas_gemv__float)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, openblas_gemv__double, double)(benchmark::State &st) {
    for (auto _ : st) {
        cblas_dgemv(CblasRowMajor, CblasTrans, this->mat->getNumRows(), this->mat->getNumCols(), 1.0,
                    this->mat->getValues(), this->mat->getRowSkip(), this->vec->getValues(), this->vec->getRowSkip(),
                    0.0, this->res->getValues(), this->res->getRowSkip());
    }
}
BENCHMARK_REGISTER_F(GemvFixture, openblas_gemv__double)->Repetitions(10)->MinWarmUpTime(10.0);

INSTANTIATE_EIGEN_GEMV(int8_t)
INSTANTIATE_EIGEN_GEMV(int32_t)
INSTANTIATE_EIGEN_GEMV(int64_t)

// gemv
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized2)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized3)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized4)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized5)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized6)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized7)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized8)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized9)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized10)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized11)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized12)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized13)
INSTANTIATE_BENCH_ALL_TYPES(generic_gemv_optimized14)

BENCHMARK_MAIN();
