/*
 * Copyright 2021 The DAPHNE Consortium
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

#ifndef SRC_RUNTIME_LOCAL_KERNELS_GEMV_H
#define SRC_RUNTIME_LOCAL_KERNELS_GEMV_H

#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <omp.h> // TODO: link

#include <cblas.h>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTRes, class DTMat, class DTVec> struct Gemv {
    static void apply(DTRes *&res, const DTMat *mat, const DTVec *vec, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <class DTRes, class DTMat, class DTVec> void gemv(DTRes *&res, const DTMat *mat, const DTVec *vec, DCTX(ctx)) {
    Gemv<DTRes, DTMat, DTVec>::apply(res, mat, vec, ctx);
}

// ****************************************************************************
// (Partial) template specializations for different data/value types
// ****************************************************************************

// ----------------------------------------------------------------------------
// DenseMatrix <- DenseMatrix @ DenseMatrix (vector)
// ----------------------------------------------------------------------------

template <> struct Gemv<DenseMatrix<double>, DenseMatrix<double>, DenseMatrix<double>> {
    static void apply(DenseMatrix<double> *&res, const DenseMatrix<double> *mat, const DenseMatrix<double> *vec,
                      DCTX(ctx)) {
        const size_t numRows = mat->getNumRows();
        const size_t numCols = mat->getNumCols();

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<double>>(numCols, 1, false);

        cblas_dgemv(CblasRowMajor, CblasTrans, numRows, numCols, 1.0, mat->getValues(), mat->getRowSkip(),
                    vec->getValues(), vec->getRowSkip(), 0.0, res->getValues(), res->getRowSkip());
    }
};

template <> struct Gemv<DenseMatrix<float>, DenseMatrix<float>, DenseMatrix<float>> {
    static void apply(DenseMatrix<float> *&res, const DenseMatrix<float> *mat, const DenseMatrix<float> *vec,
                      DCTX(ctx)) {
        const size_t numRows = mat->getNumRows();
        const size_t numCols = mat->getNumCols();

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<float>>(numCols, 1, false);

        cblas_sgemv(CblasRowMajor, CblasTrans, numRows, numCols, 1.0, mat->getValues(), mat->getRowSkip(),
                    vec->getValues(), vec->getRowSkip(), 0.0, res->getValues(), res->getRowSkip());
    }
};

template <typename RT, typename MT, typename VT>
struct Gemv<DenseMatrix<RT>, DenseMatrix<MT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<RT> *&res, const DenseMatrix<MT> *lhs, const DenseMatrix<VT> *rhs, DCTX(ctx)) {
        const size_t lhs_nr_row = lhs->getNumRows();
        const size_t lhs_nr_col = lhs->getNumCols();
        const size_t rhs_nr_row = rhs->getNumRows();
        const size_t rhs_nr_col = rhs->getNumCols();

        if (rhs_nr_col != 1)
            throw std::runtime_error(std::format("Rhs is not a vec: x[{}x{}]", rhs_nr_row, rhs_nr_col));

        // normally we would check nr of col of matrix == nr of row of vector
        // as we transpose we need to check: nr of row of matrix == nr of row of vector
        if (lhs_nr_row != rhs_nr_row)
            throw std::runtime_error(
                std::format("Gemv[A @ x] - #cols of matrix and #rows of vector must be the: matrix[{}x{}], vec[{}x{}]",
                            lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col));

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<RT>>(lhs_nr_col, 1, true);

        ctx->logger->info("gemv_optimized(A[{},{}], x[{},{}])", lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col);

        const MT *mat_values = mat->getValues();
        const size_t mat_skip = mat->getRowSkip();

        const VT *vec_values = vec->getValues();

        RT *res_values = res->getValues();

        const size_t num_rows = lhs_nr_row;
        const size_t num_cols = lhs_nr_col;

        // As we unroll the loop manually (which helps the compilers autovectorizer) we have a tail. Here we compute the size of the tail
        const size_t mat_col_vec_max = num_cols - (num_cols % 4);

        // As the matrix is transposed we load -> fma -> store each column of the result vector, if the matrix was not transposed we could accumulate in a single register
#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
        for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
            const VT vv = vec_values[mat_row];
            for (size_t mat_col = 0; mat_col < mat_col_vec_max; mat_col += 4) {
                res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
                res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
                res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
                res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
            }


            // Tail
            for (size_t mat_col_remaining = mat_col_vec_max; mat_col_remaining < num_cols; ++mat_col_remaining) {
                res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
            }
        }
};



// ----------------------------------------------------------------------------
// DenseMatrix <- CSRMatrix @ DenseMatrix (vector)
// ----------------------------------------------------------------------------

template <typename VT> struct Gemv<DenseMatrix<VT>, CSRMatrix<VT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, const CSRMatrix<VT> *mat, const DenseMatrix<VT> *vec, DCTX(ctx)) {
        const size_t nr1 = mat->getNumRows();
        [[maybe_unused]] const size_t nc1 = mat->getNumCols();

        [[maybe_unused]] const size_t nr2 = vec->getNumRows();
        const size_t nc2 = vec->getNumCols();

        if (nc1 != nr2) {
            throw std::runtime_error("Gemv - #cols of mat and #rows of vec must be the same");
        }

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<VT>>(nr1, nc2, false);

        const VT *valuesRhs = vec->getValues();
        VT *valuesRes = res->getValues();

        const size_t rowSkipRhs = vec->getRowSkip();
        const size_t rowSkipRes = res->getRowSkip();

        memset(valuesRes, VT(0), sizeof(VT) * nr1 * nc2);
        for (size_t r = 0; r < nr1; r++) {
            const size_t rowNumNonZeros = mat->getNumNonZeros(r);
            const size_t *rowColIdxs = mat->getColIdxs(r);
            const VT *rowValues = mat->getValues(r);

            const size_t rowIdxRes = r * rowSkipRes;
            for (size_t i = 0; i < rowNumNonZeros; i++) {
                const size_t c = rowColIdxs[i];
                const size_t rowIdxRhs = c * rowSkipRhs;

                for (size_t j = 0; j < nc2; j++) {
                    valuesRes[rowIdxRes + j] += rowValues[i] * valuesRhs[rowIdxRhs + j];
                }
            }
        }
    }
};
#endif // SRC_RUNTIME_LOCAL_KERNELS_GEMV_H
