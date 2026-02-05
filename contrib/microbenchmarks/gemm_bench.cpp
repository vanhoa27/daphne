#include <Eigen/Dense>
#include <Eigen/src/Core/util/Constants.h>
#include <benchmark/benchmark.h>
#include <cblas.h>
#include <cstdlib>
#include <gemm.hpp>

#define INSTANTIATE_BENCH_ALL_TYPES(FUNC)                                                                              \
    INSTANTIATE_BENCH(int8_t, FUNC)                                                                                    \
    INSTANTIATE_BENCH(int32_t, FUNC)                                                                                   \
    INSTANTIATE_BENCH(int64_t, FUNC)                                                                                   \
    INSTANTIATE_BENCH(float, FUNC)                                                                                     \
    INSTANTIATE_BENCH(double, FUNC)

#define INSTANTIATE_BENCH(TYPE, FUNC)                                                                                  \
    BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, FUNC##__##TYPE, TYPE)(benchmark::State & st) {                            \
        for (auto _ : st) {                                                                                            \
            FUNC<TYPE>(this->res, this->lhs, this->rhs);                                                               \
        }                                                                                                              \
    }                                                                                                                  \
    BENCHMARK_REGISTER_F(GemmFixture, FUNC##__##TYPE)->Repetitions(10)->MinWarmUpTime(10.0);

#define LHS_ROWS 1024
#define RHS_COLS 1024

template <typename VT> class GemmFixture : public benchmark::Fixture {
  public:
    DenseMatrix<VT> *res = DataObjectFactory::create<DenseMatrix<VT>>(LHS_ROWS, RHS_COLS, true);
    DenseMatrix<VT> *lhs = DataObjectFactory::create<DenseMatrix<VT>>(LHS_ROWS, RHS_COLS, true);
    DenseMatrix<VT> *rhs = DataObjectFactory::create<DenseMatrix<VT>>(LHS_ROWS, RHS_COLS, true);

    void SetUp(::benchmark::State &state) override {
        auto *res_values = res->getValues();
        auto *lhs_values = lhs->getValues();
        auto *rhs_values = rhs->getValues();

        const size_t res_skip = res->getRowSkip();

        for (size_t rows{0}; rows < LHS_ROWS; ++rows) {
            // TODO: use fixed rand numbers
            for (size_t cols{0}; cols < RHS_COLS; ++cols) {
                res_values[rows * res_skip + cols] = rand() % 101;
                lhs_values[rows * res_skip + cols] = rand() % 101;
                rhs_values[rows * res_skip + cols] = rand() % 101;
            }
        }
    }
    void TearDown(::benchmark::State &state) override {}
};


// BENCHMARK_TEMPLATE_DEFINE_F(GemmFixture, openblas_gemv__float, float)(benchmark::State &st) {
//     for (auto _ : st) {
//         cblas_sgemv(CblasRowMajor, CblasTrans, this->lhs->getNumRows(), this->lhs->getNumCols(), 1.0,
//                     this->lhs->getValues(), this->lhs->getRowSkip(), this->rhs->getValues(), this->rhs->getRowSkip(),
//                     0.0, this->res->getValues(), this->res->getRowSkip());
//     }
// }
// BENCHMARK_REGISTER_F(GemmFixture, openblas_gemv__float)->Repetitions(10)->MinWarmUpTime(10.0);


INSTANTIATE_BENCH_ALL_TYPES(generic_mat_mul_NN)
INSTANTIATE_BENCH_ALL_TYPES(generic_mat_mul_NT)
INSTANTIATE_BENCH_ALL_TYPES(generic_mat_mul_TN)
INSTANTIATE_BENCH_ALL_TYPES(generic_mat_mul_TT)


