#pragma once

#include <format>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs> struct GemvOptimized {
    static void apply(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs>
void gemv_optimized(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, DCTX(ctx)) {
    GemvOptimized<DTRes, DTLhs, DTRhs>::apply(res, lhs, rhs, ctx);
}

// ----------------------------------------------------------------------------
// DenseMatrix <- DenseMatrix, DenseMatrix
// ----------------------------------------------------------------------------

template <typename VT> struct GemvOptimized<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, DCTX(ctx)) {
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
            res = DataObjectFactory::create<DenseMatrix<VT>>(lhs_nr_col, 1, true);

        ctx->logger->info("gemv_optimized(A[{},{}], x[{},{}])", lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col);

        generic_gemv_optimized<VT>(res, lhs, rhs);
    }
};

template <class VT>
inline void generic_gemv_optimized(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {

    for (size_t mat_col{0}; mat_col < mat->getNumCols(); ++mat_col) {
        VT agg{0};
        for (size_t mat_row{0}; mat_row < mat->getNumRows(); ++mat_row) {
            const VT mv = mat->get(mat_row, mat_col);
            const VT vv = vec->get(mat_row, 0);
            agg += mv * vv;
        }

        res->set(mat_col, 0, agg);
    }
}
template <class VT>
inline void generic_gemv_optimized2(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    // reordering for better cache access
    for (size_t mat_row{0}; mat_row < mat->getNumRows(); ++mat_row) {
        const VT vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat->getNumCols(); ++mat_col) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
        }
    }
}

template <class VT>
inline void generic_gemv_optimized3(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 4); mat_col += 4) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 4)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

template <class VT>
inline void generic_gemv_optimized4(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];
        // This is the version for int64_t as it can only multiply 4
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 4); mat_col += 4) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 4)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

template <>
inline void generic_gemv_optimized4(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                    const DenseMatrix<int8_t> *vec) {

    const int8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *vec_values = vec->getValues();

    int8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int8_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 32); mat_col += 32) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
            res_values[mat_col + 4] += mat_values[mat_row * mat_skip + mat_col + 4] * vv;
            res_values[mat_col + 5] += mat_values[mat_row * mat_skip + mat_col + 5] * vv;
            res_values[mat_col + 6] += mat_values[mat_row * mat_skip + mat_col + 6] * vv;
            res_values[mat_col + 7] += mat_values[mat_row * mat_skip + mat_col + 7] * vv;
            res_values[mat_col + 8] += mat_values[mat_row * mat_skip + mat_col + 8] * vv;
            res_values[mat_col + 9] += mat_values[mat_row * mat_skip + mat_col + 9] * vv;
            res_values[mat_col + 10] += mat_values[mat_row * mat_skip + mat_col + 10] * vv;
            res_values[mat_col + 11] += mat_values[mat_row * mat_skip + mat_col + 11] * vv;
            res_values[mat_col + 12] += mat_values[mat_row * mat_skip + mat_col + 12] * vv;
            res_values[mat_col + 13] += mat_values[mat_row * mat_skip + mat_col + 13] * vv;
            res_values[mat_col + 14] += mat_values[mat_row * mat_skip + mat_col + 14] * vv;
            res_values[mat_col + 15] += mat_values[mat_row * mat_skip + mat_col + 15] * vv;
            res_values[mat_col + 16] += mat_values[mat_row * mat_skip + mat_col + 16] * vv;
            res_values[mat_col + 17] += mat_values[mat_row * mat_skip + mat_col + 17] * vv;
            res_values[mat_col + 18] += mat_values[mat_row * mat_skip + mat_col + 18] * vv;
            res_values[mat_col + 19] += mat_values[mat_row * mat_skip + mat_col + 19] * vv;
            res_values[mat_col + 20] += mat_values[mat_row * mat_skip + mat_col + 20] * vv;
            res_values[mat_col + 21] += mat_values[mat_row * mat_skip + mat_col + 21] * vv;
            res_values[mat_col + 22] += mat_values[mat_row * mat_skip + mat_col + 22] * vv;
            res_values[mat_col + 23] += mat_values[mat_row * mat_skip + mat_col + 23] * vv;
            res_values[mat_col + 24] += mat_values[mat_row * mat_skip + mat_col + 24] * vv;
            res_values[mat_col + 25] += mat_values[mat_row * mat_skip + mat_col + 25] * vv;
            res_values[mat_col + 26] += mat_values[mat_row * mat_skip + mat_col + 26] * vv;
            res_values[mat_col + 27] += mat_values[mat_row * mat_skip + mat_col + 27] * vv;
            res_values[mat_col + 28] += mat_values[mat_row * mat_skip + mat_col + 28] * vv;
            res_values[mat_col + 29] += mat_values[mat_row * mat_skip + mat_col + 29] * vv;
            res_values[mat_col + 30] += mat_values[mat_row * mat_skip + mat_col + 30] * vv;
            res_values[mat_col + 31] += mat_values[mat_row * mat_skip + mat_col + 31] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 32)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

template <>
inline void generic_gemv_optimized4(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                    const DenseMatrix<int32_t> *vec) {

    const int32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *vec_values = vec->getValues();

    int32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int32_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 8); mat_col += 8) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
            res_values[mat_col + 4] += mat_values[mat_row * mat_skip + mat_col + 4] * vv;
            res_values[mat_col + 5] += mat_values[mat_row * mat_skip + mat_col + 5] * vv;
            res_values[mat_col + 6] += mat_values[mat_row * mat_skip + mat_col + 6] * vv;
            res_values[mat_col + 7] += mat_values[mat_row * mat_skip + mat_col + 7] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 8)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 32); mat_col += 32) {
template <class VT>
