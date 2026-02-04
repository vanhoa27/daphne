// #include <Eigen/Dense>
// #include <Eigen/src/Core/util/Constants.h>
// #include <benchmark/benchmark.h>
// #include <cblas.h>
// #include <cstdlib>
// #include <gemv.hpp>
//
// #define VEC_ROWS 16384
// #define MAT_COLS 16384
//
// template <typename VT> class GemvFixture : public benchmark::Fixture {
//   public:
//     DenseMatrix<VT> *res = DataObjectFactory::create<DenseMatrix<VT>>(VEC_ROWS, 1, true);
//     DenseMatrix<VT> *mat = DataObjectFactory::create<DenseMatrix<VT>>(VEC_ROWS, MAT_COLS, true);
//     DenseMatrix<VT> *vec = DataObjectFactory::create<DenseMatrix<VT>>(VEC_ROWS, 1, true);
//
//     void SetUp(::benchmark::State &state) override {
//         auto res_values = res->getValues();
//         auto vec_values = vec->getValues();
//         auto res_skip = res->getRowSkip();
//
//         auto mat_values = mat->getValues();
//         auto mat_skip = res->getRowSkip();
//
//         for (size_t rows{0}; rows < VEC_ROWS; ++rows) {
//             for (size_t cols{0}; cols < 1; ++cols) {
//                 res_values[rows * res_skip + cols] = rand() % 101;
//                 vec_values[rows * res_skip + cols] = rand() % 101;
//             }
//             for (size_t mat_cols{0}; mat_cols < MAT_COLS; ++mat_cols) {
//                 mat_values[rows * mat_skip + mat_cols] = rand() % 101;
//             }
//         }
//     }
//     void TearDown(::benchmark::State &state) override {
//         // auto res_values = res->getValues();
//         // auto res_skip = res->getRowSkip();
//         // for (size_t rows{0}; rows < VEC_ROWS; ++rows) {
//         //     for (size_t cols{0}; cols < 1; ++cols) {
//         //         VT tmp = res_values[rows * res_skip + cols];
//         //         std::cout << tmp << ", ";
//         //     }
//         //     std::cout << '\n';
//         // }
//     }
// };
//
// // generic version
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized__int8_t, int8_t)(benchmark::State &st) {
//     for (auto _ : st)
//         generic_gemv_optimized<int8_t>(this->res, this->mat, this->vec);
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized__int8_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized__int32_t, int32_t)(benchmark::State &st) {
//     for (auto _ : st)
//         generic_gemv_optimized<int32_t>(this->res, this->mat, this->vec);
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized__int32_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized__int64_t, int64_t)(benchmark::State &st) {
//     for (auto _ : st)
//         generic_gemv_optimized<int64_t>(this->res, this->mat, this->vec);
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized__int64_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // optimized 2
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_2__int8_t, int8_t)(benchmark::State &st) {
//     for (auto _ : st)
//         generic_gemv_optimized2<int8_t>(this->res, this->mat, this->vec);
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_2__int8_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_2__int32_t, int32_t)(benchmark::State &st) {
//     for (auto _ : st)
//         generic_gemv_optimized2<int32_t>(this->res, this->mat, this->vec);
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_2__int32_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_2__int64_t, int64_t)(benchmark::State &st) {
//     for (auto _ : st)
//         generic_gemv_optimized2<int64_t>(this->res, this->mat, this->vec);
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_2__int64_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // optimized 3
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_3__int8_t, int8_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized3<int8_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_3__int8_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_3__int32_t, int32_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized3<int32_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_3__int32_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_3__int64_t, int64_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized3<int64_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_3__int64_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // optimized 4
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_4__int8_t, int8_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized4<int8_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_4__int8_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_4__int32_t, int32_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized4<int32_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_4__int32_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_4__int64_t, int64_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized4<int64_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_4__int64_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // optimized 5
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_5__int8_t, int8_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized5<int8_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_5__int8_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_5__int32_t, int32_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized5<int32_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_5__int32_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_5__int64_t, int64_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized5<int64_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_5__int64_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // generic 6
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_6__int32_t, int32_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized6<int32_t>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_6__int32_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // double/floats
//
// // stub for openblas
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, openblas_gemv__float, float)(benchmark::State &st) {
//     for (auto _ : st) {
//         cblas_sgemv(CblasRowMajor, CblasTrans, this->mat->getNumRows(), this->mat->getNumCols(), 1.0,
//                     this->mat->getValues(), this->mat->getRowSkip(), this->vec->getValues(), this->vec->getRowSkip(),
//                     0.0, this->res->getValues(), this->res->getRowSkip());
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, openblas_gemv__float)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, openblas_gemv__double, double)(benchmark::State &st) {
//     for (auto _ : st) {
//         cblas_dgemv(CblasRowMajor, CblasTrans, this->mat->getNumRows(), this->mat->getNumCols(), 1.0,
//                     this->mat->getValues(), this->mat->getRowSkip(), this->vec->getValues(), this->vec->getRowSkip(),
//                     0.0, this->res->getValues(), this->res->getRowSkip());
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, openblas_gemv__double)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // floats/ double impls
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_5__float, float)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized5<float>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_5__float)->Repetitions(10)->MinWarmUpTime(10.0);
//
// // eigen -> we are way faster... prolly transpose is expensive
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, eigen_int8_t, int8_t)(benchmark::State &st) {
//     for (auto _ : st) {
//         auto m = this->mat->getNumRows();
//         auto n = this->mat->getNumCols();
//         auto lda = this->mat->getRowSkip();
//         auto incx = this->vec->getRowSkip();
//         auto incy = this->res->getRowSkip();
//         const auto A = this->mat->getValues();
//         const auto x = this->vec->getValues();
//         auto y = this->res->getValues();
//         auto e_A = Eigen::Matrix<int8_t, Eigen::Dynamic, Eigen::Dynamic>::Map(
//                        A, m, n, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, lda))
//                        .transpose();
//
//         auto e_x = Eigen::Matrix<int8_t, Eigen::Dynamic, Eigen::Dynamic>::Map(
//             x, m, 1, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, incx));
//
//         auto e_y = Eigen::Matrix<int8_t, Eigen::Dynamic, Eigen::Dynamic>::Map(
//             y, n, 1, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, incy));
//         e_y.noalias() = e_A * e_x;
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, eigen_int8_t)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_TEMPLATE_DEFINE_F(GemvFixture, generic_optimized_5__double, double)(benchmark::State &st) {
//     for (auto _ : st) {
//         generic_gemv_optimized5<double>(this->res, this->mat, this->vec);
//     }
// }
// BENCHMARK_REGISTER_F(GemvFixture, generic_optimized_5__double)->Repetitions(10)->MinWarmUpTime(10.0);
//
// BENCHMARK_MAIN();
