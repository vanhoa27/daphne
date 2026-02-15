#include <benchmark/benchmark.h>
#include <cblas.h>
#include <cstdlib>
#include <syrk.hpp>

#ifndef MAT_DIM
#define MAT_DIM 8192
#endif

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
    BENCHMARK_TEMPLATE_DEFINE_F(SyrkFixture, FUNC##__##TYPE, TYPE, MAT_DIM)(benchmark::State & st) {                   \
        for (auto _ : st) {                                                                                            \
            FUNC<DenseMatrix<TYPE>>(this->res, this->mat, true, nullptr);                                              \
        }                                                                                                              \
    }                                                                                                                  \
    BENCHMARK_REGISTER_F(SyrkFixture, FUNC##__##TYPE)->Repetitions(10)->MinWarmUpTime(10.0);

template <typename VT, const size_t DIM> class SyrkFixture : public benchmark::Fixture {
  public:
    DenseMatrix<VT> *res = DataObjectFactory::create<DenseMatrix<VT>>(DIM, DIM, true);
    DenseMatrix<VT> *mat = DataObjectFactory::create<DenseMatrix<VT>>(DIM, DIM, true);

    void SetUp(::benchmark::State &state) override {
        auto res_values = res->getValues();
        auto res_skip = res->getRowSkip();

        auto mat_values = mat->getValues();
        auto mat_skip = res->getRowSkip();

        srand(4); // chosen by fair dice roll, guaranteed to be random

        // we only generate numbers between 0 and 100
        for (size_t rows{0}; rows < MAT_DIM; ++rows) {
            for (size_t cols{0}; cols < MAT_DIM; ++cols) {
                res_values[rows * res_skip + cols] = rand() % 101;
            }
            for (size_t mat_cols{0}; mat_cols < MAT_DIM; ++mat_cols) {
                mat_values[rows * mat_skip + mat_cols] = rand() % 101;
            }
        }

        std::string label;
        const char *slurm_jobid = std::getenv("SLURM_JOBID");
        if (slurm_jobid != nullptr) {
            label = std::format("matrix:{}:{};job={}", MAT_DIM, MAT_DIM, slurm_jobid);
        } else {
            label = std::format("matrix:{}:{}", MAT_DIM, MAT_DIM);
        }

        state.SetLabel(label);
    }
    void TearDown(::benchmark::State &state) override {}
};

// baseline
BENCHMARK_TEMPLATE_DEFINE_F(SyrkFixture, openblas_syrk__float, float, MAT_DIM)(benchmark::State &st) {
    for (auto _ : st) {
        cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, this->mat->getNumRows(), this->mat->getNumCols(), 1.0,
                    this->mat->getValues(), this->mat->getRowSkip(), 0.0, this->res->getValues(),
                    this->res->getNumRows());
    }
}
BENCHMARK_REGISTER_F(SyrkFixture, openblas_syrk__float)->Repetitions(10)->MinWarmUpTime(10.0);

BENCHMARK_TEMPLATE_DEFINE_F(SyrkFixture, openblas_syrk__double, double, MAT_DIM)(benchmark::State &st) {
    for (auto _ : st) {
        cblas_dsyrk(CblasRowMajor, CblasLower, CblasTrans, this->mat->getNumRows(), this->mat->getNumCols(), 1.0,
                    this->mat->getValues(), this->mat->getRowSkip(), 0.0, this->res->getValues(),
                    this->res->getNumRows());
    }
}
BENCHMARK_REGISTER_F(SyrkFixture, openblas_syrk__double)->Repetitions(10)->MinWarmUpTime(10.0);

// syrk
INSTANTIATE_BENCH_ALL_TYPES(syrk_optimized)

BENCHMARK_MAIN();
