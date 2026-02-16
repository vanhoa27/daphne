/*
 * Copyright 2026 The DAPHNE Consortium
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "run_tests.h"
#include "runtime/local/datastructures/DataObjectFactory.h"
#include <Eigen/Dense>
#include <Eigen/src/Core/util/Constants.h>
#include <runtime/local/datagen/GenGivenVals.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <runtime/local/kernels/CheckEq.h>
#include <runtime/local/kernels/Gemv.h>
#include <runtime/local/kernels/Transpose.h>

#include <tags.h>

#include <catch.hpp>

#include <random>
#include <tuple>
#include <vector>
#include <cstdlib>
#include <type_traits>

#define VALUE_TYPES int8_t, uint8_t, int32_t, uint32_t, int64_t, uint64_t


template <class DT> void gemvEigen(DT *&res, const DT *mat, const DT *vec) {
    auto m = mat->getNumRows();
    auto n = mat->getNumCols();
    auto lda = mat->getRowSkip();

    using T = typename DT::value_type;

    if (res == nullptr)
        res = DataObjectFactory::create<DT>(n, 1, true);

    auto incx = vec->getRowSkip();
    auto incy = res->getRowSkip();

    const auto A = mat->getValues();
    const auto x = vec->getValues();
    auto y = res->getValues();

    auto e_A = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Map(
        A, m, n, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, lda))
        .transpose();

    auto e_x = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Map(
        x, m, 1, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, incx));
    auto e_y = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Map(
        y, n, 1, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(1, incy));
    e_y.noalias() = e_A * e_x;
}

template <class DT> void checkGemv(const DT *mat, const DT *vec, DCTX(dctx)) {
    // Check `t(mat) @ vec`.
    {
        DT *resExp = nullptr;
        gemvEigen(resExp, mat, vec);

        DT *resAct = nullptr;
        gemv<DT,DT,DT>(resAct, mat, vec, dctx);

        CHECK(*resAct == *resExp);
        DataObjectFactory::destroy(resExp);
    }
}

TEMPLATE_PRODUCT_TEST_CASE("Gemv", TAG_KERNELS, (DenseMatrix), (VALUE_TYPES)) {
    using DT = TestType;
    using T = typename DT::value_type;
    auto dctx = setupContextAndLogger();

    // Create the sizes to benchmark
    std::vector<std::tuple<size_t,size_t>> matrix_sizes = {std::make_tuple(4,5), std::make_tuple(100,100), std::make_tuple(142,100), std::make_tuple(100,400), std::make_tuple(260, 260), std::make_tuple(512,512), std::make_tuple(1024, 1024), std::make_tuple(40, 65), std::make_tuple(11,11), std::make_tuple(22,22), std::make_tuple(33,33), std::make_tuple(44,44), std::make_tuple(55,55)};

    std::mt19937 rng(4); // for reproduibility, decided by a fair dice roll

    for (auto size_tup: matrix_sizes) {
        size_t num_rows = std::get<0>(size_tup);
        size_t num_cols = std::get<1>(size_tup);

        // Create matrix
        DT *mat = DataObjectFactory::create<DT>(num_rows, num_cols, true);
        auto mat_values = mat->getValues();
        auto mat_skip = mat->getRowSkip();

        // Create vector
        DT *vec = DataObjectFactory::create<DT>(num_rows, 1, true);
        auto vec_values = vec->getValues();

        // Initialize the matrix/vector with values
        for(size_t i{0}; i < num_rows; ++i){
            if constexpr (std::is_floating_point_v<T>){
                std::uniform_real_distribution<T> distribution(-1.0, 1.0);

                vec_values[i] = distribution(rng);
            } else if (std::is_unsigned_v<T>) {
                std::uniform_int_distribution<T> distribution(0, 100);

                vec_values[i] = distribution(rng);
            } else {
                std::uniform_int_distribution<T> distribution(-100, 100);
                vec_values[i] = distribution(rng);
            }
            for (size_t j{0}; j < num_cols; ++j){
                if constexpr (std::is_floating_point_v<T>){
                    std::uniform_real_distribution<T> distribution(-1.0, 1.0);

                    mat_values[i * mat_skip + j] = distribution(rng);
                } else if (std::is_unsigned_v<T>) {
                    std::uniform_int_distribution<T> distribution(0, 100);

                    mat_values[i * mat_skip + j] = distribution(rng);
                } else {
                    std::uniform_int_distribution<T> distribution(-100, 100);
                    mat_values[i * mat_skip + j] = distribution(rng);
                }
            }
        }

        // Check our gemv implementation against Eigen
        checkGemv(mat, vec, dctx.get());

        // Clean up data
        DataObjectFactory::destroy(mat, vec);
    }
}
