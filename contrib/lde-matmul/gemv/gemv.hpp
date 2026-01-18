#pragma once

#include <format>
#include <iostream>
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
        const size_t lhs_nr_col = lhs->getNumCols();
        const size_t lhs_nr_row = lhs->getNumRows();
        const size_t rhs_nr_col = rhs->getNumCols();
        const size_t rhs_nr_row = rhs->getNumRows();

        if (lhs_nr_row == 1) { // t(x) @ A
            if (lhs_nr_col != rhs_nr_row) {
                throw std::runtime_error(std::format("Gemv[t(x) @ A] - #cols of vector and #rows of matrix must be the "
                                                     "same: matrix[{}x{}], vec[{}x{}]",
                                                     lhs_nr_col, lhs_nr_row, rhs_nr_col, rhs_nr_row));
            }

            if (res == nullptr)
                res = DataObjectFactory::create<DenseMatrix<VT>>(1, rhs_nr_col, true);

            generic_gemv_xA<VT>(res, lhs, rhs, ctx);
        } else if (rhs_nr_col == 1) { // A @ x
            if (lhs_nr_col != rhs_nr_row) {
                throw std::runtime_error(std::format(
                    "Gemv[A @ x] - #rows of matrix and #cols of vector must be the: matrix[{}x{}], vec[{}x{}]",
                    lhs_nr_col, lhs_nr_row, rhs_nr_col, rhs_nr_row));
            }

            if (res == nullptr)
                res = DataObjectFactory::create<DenseMatrix<VT>>(rhs_nr_row, 1, true);

            generic_gemv_Ax<VT>(res, lhs, rhs, ctx);
        } else {
            throw std::runtime_error("Gemv - Neither lhs nor rhs is a vec");
        }
    }
};

template <class VT>
void generic_gemv_Ax(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, DCTX(ctx)) {
    for (size_t mat_row{0}; mat_row < lhs->getNumRows(); ++mat_row) {
        VT agg{0};
        for (size_t mat_col{0}; mat_col < lhs->getNumCols(); ++mat_col) {
            const VT mat_val = lhs->get(mat_row, mat_col);
            const VT vec_val = rhs->get(mat_col, 0);

            agg += mat_val * vec_val;
        }

        res->set(mat_row, 0, agg);
    }
}

template <class VT>
void generic_gemv_xA(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, DCTX(ctx)) {
    for (size_t mat_col{0}; mat_col < rhs->getNumCols(); ++mat_col) {
        VT agg{0};
        for (size_t mat_row{0}; mat_row < rhs->getNumRows(); ++mat_row) {
            const VT vec_val = lhs->get(0, mat_row);
            const VT mat_val = rhs->get(mat_row, mat_col);

            agg += vec_val * mat_val;
        }

        res->set(0, mat_col, agg);
    }
}
