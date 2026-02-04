#include <Eigen/Dense>
#include <Eigen/src/Core/util/Constants.h>
#include <benchmark/benchmark.h>
#include <cblas.h>
#include <cstdlib>
#include <gemv.hpp>

#define ROWS 16384
#define COLS 16384

template <typename VT> class GemvFixture : public benchmark::Fixture {
  public:
    DenseMatrix<VT> *res = DataObjectFactory::create<DenseMatrix<VT>>(ROWS, COLS, false);
    DenseMatrix<VT> *lhs = DataObjectFactory::create<DenseMatrix<VT>>(ROWS, COLS, false);
    DenseMatrix<VT> *rhs = DataObjectFactory::create<DenseMatrix<VT>>(ROWS, COLS, false);

    void SetUp(::benchmark::State &state) override {
        auto res_values = res->getValues();
        auto lhs_values = lhs->getValues();
        auto rhs_values = rhs->getValues();

        auto res_skip = res->getRowSkip();
        auto lhs_skip = lhs->getRowSkip();
        auto rhs_skip = rhs->getRowSkip();

        for (size_t rows{0}; rows < ROWS; ++rows) {
            for (size_t cols{0}; cols < COLS; ++cols) {
                res_values[rows * res_skip + cols] = rand() % 101;
                lhs_values[rows * lhs_skip + cols] = rand() % 101;
                rhs_values[rows * rhs_skip + cols] = rand() % 101;
            }
        }
    }
    void TearDown(::benchmark::State &state) override {
        // auto res_values = res->getValues();
        // auto res_skip = res->getRowSkip();
        // for (size_t rows{0}; rows < VEC_ROWS; ++rows) {
        //     for (size_t cols{0}; cols < 1; ++cols) {
        //         VT tmp = res_values[rows * res_skip + cols];
        //         std::cout << tmp << ", ";
        //     }
        //     std::cout << '\n';
        // }
    }
};

BENCHMARK_MAIN();
