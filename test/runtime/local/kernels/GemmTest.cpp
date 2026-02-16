/*
 * Copyright 2024 The DAPHNE Consortium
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

#include <runtime/local/datastructures/ChunkedTensor.h>
#include <runtime/local/datastructures/ContiguousTensor.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/ValueTypeUtils.h>
#include <runtime/local/kernels/MatMul.h>

#include <tags.h>

#include <catch.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>


template <typename T>
void launch_gemm(bool transa, bool transb, int32_t m, int32_t n, int32_t k,
                 T alpha, const T *A, int32_t lda, const T *B, int32_t ldb,
                 T beta, T *C, int32_t ldc);

#define GEMM_VALUE_TYPES float, double, int32_t, int64_t, uint32_t, uint64_t, int8_t, uint8_t

TEMPLATE_TEST_CASE("GEMM direct", TAG_KERNELS, GEMM_VALUE_TYPES) {
    using VT = TestType;

    // 3x3 * 3x3
    SECTION("square GEMM") {
        const int32_t m = 3, n = 3, k = 3;
        auto *lhs = DataObjectFactory::create<DenseMatrix<VT>>(m, k, false);
        auto *rhs = DataObjectFactory::create<DenseMatrix<VT>>(k, n, false);
        auto *res = DataObjectFactory::create<DenseMatrix<VT>>(m, n, false);

        // lhs = [[1,2,3],[3,1,2],[2,3,1]]
        VT lhsVals[] = {1,2,3, 3,1,2, 2,3,1};
        // rhs = same
        VT rhsVals[] = {1,2,3, 3,1,2, 2,3,1};
        // expected = [[13,13,10],[10,13,13],[13,10,13]]
        VT expVals[] = {13,13,10, 10,13,13, 13,10,13};

        std::memcpy(lhs->getValues(), lhsVals, sizeof(lhsVals));
        std::memcpy(rhs->getValues(), rhsVals, sizeof(rhsVals));

        launch_gemm<VT>(false, false, m, n, k, VT(1), lhs->getValues(), lhs->getRowSkip(),
                         rhs->getValues(), rhs->getRowSkip(), VT(0), res->getValues(), res->getRowSkip());

        for (int32_t i = 0; i < m; i++)
            for (int32_t j = 0; j < n; j++)
                CHECK(res->get(i, j) == expVals[i * n + j]);

        DataObjectFactory::destroy(lhs, rhs, res);
    }

    // 2x4 * 4x2
    SECTION("non-square GEMM") {
        const int32_t m = 2, n = 2, k = 4;
        auto *lhs = DataObjectFactory::create<DenseMatrix<VT>>(m, k, false);
        auto *rhs = DataObjectFactory::create<DenseMatrix<VT>>(k, n, false);
        auto *res = DataObjectFactory::create<DenseMatrix<VT>>(m, n, false);

        VT lhsVals[] = {1,0,3,0, 0,0,2,0};
        VT rhsVals[] = {0,1, 2,0, 1,1, 0,0};
        // expected: [[3,4],[2,2]]
        VT expVals[] = {3,4, 2,2};

        std::memcpy(lhs->getValues(), lhsVals, sizeof(lhsVals));
        std::memcpy(rhs->getValues(), rhsVals, sizeof(rhsVals));

        launch_gemm<VT>(false, false, m, n, k, VT(1), lhs->getValues(), lhs->getRowSkip(),
                         rhs->getValues(), rhs->getRowSkip(), VT(0), res->getValues(), res->getRowSkip());

        for (int32_t i = 0; i < m; i++)
            for (int32_t j = 0; j < n; j++)
                CHECK(res->get(i, j) == expVals[i * n + j]);

        DataObjectFactory::destroy(lhs, rhs, res);
    }

    // transA and transB
    SECTION("transposed GEMM") {
        const int32_t m = 3, n = 3, k = 3;
        auto *lhs = DataObjectFactory::create<DenseMatrix<VT>>(k, m, false); // stored transposed
        auto *rhs = DataObjectFactory::create<DenseMatrix<VT>>(n, k, false); // stored transposed
        auto *res = DataObjectFactory::create<DenseMatrix<VT>>(m, n, false);

        // lhs stored as 3x3 but will be read transposed
        VT lhsVals[] = {1,2,3, 3,1,2, 2,3,1};  // transA -> cols become rows
        VT rhsVals[] = {1,2,3, 3,1,2, 2,3,1};  // transB -> cols become rows

        std::memcpy(lhs->getValues(), lhsVals, sizeof(lhsVals));
        std::memcpy(rhs->getValues(), rhsVals, sizeof(rhsVals));

        // A^T * B^T = same matrix squared but with transposed access
        VT expVals[] = {13,10,13, 13,13,10, 10,13,13};

        launch_gemm<VT>(true, true, m, n, k, VT(1), lhs->getValues(), lhs->getRowSkip(),
                         rhs->getValues(), rhs->getRowSkip(), VT(0), res->getValues(), res->getRowSkip());

        for (int32_t i = 0; i < m; i++)
            for (int32_t j = 0; j < n; j++)
                CHECK(res->get(i, j) == expVals[i * n + j]);

        DataObjectFactory::destroy(lhs, rhs, res);
    }
}
