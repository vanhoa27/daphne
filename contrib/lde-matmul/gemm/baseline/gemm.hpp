#pragma once
// #include <iostream>
#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <stdexcept>

// IWYU pragma: begin_exports
#include "gemm_blis_macro_kernel.hpp"
#include "gemm_optimized_NN.hpp"
#include "gemm_optimized_NT.hpp"
#include "gemm_optimized_TN.hpp"
#include "gemm_optimized_TT.hpp"
// IWYU pragma: end_exports

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs> struct MatMulGeneric {
    static void apply(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, bool transa, bool transb, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs>
void gemm_generic(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, bool transa, bool transb, DCTX(ctx)) {
    MatMulGeneric<DTRes, DTLhs, DTRhs>::apply(res, lhs, rhs, transa, transb, ctx);
}

// ----------------------------------------------------------------------------
// DenseMatrix <- DenseMatrix, DenseMatrix
// ----------------------------------------------------------------------------

template <typename VT> struct MatMulGeneric<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, bool transa,
                      bool transb, DCTX(ctx)) {

        const size_t rows = transa ? lhs->getNumCols() : lhs->getNumRows();
        const size_t cols = transb ? rhs->getNumRows() : rhs->getNumCols();
        const size_t innersLhs = transa ? lhs->getNumRows() : lhs->getNumCols();
        const size_t innersRhs = transb ? rhs->getNumCols() : rhs->getNumRows();

        if (innersLhs != innersRhs) {
            throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
        }

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<VT>>(rows, cols, false);

        if (!transa && !transb) {
            gemm_blis_lhs_per_thread<VT, false, false>(res, lhs, rhs);
        } else if (!transa && transb) {
            gemm_blis_lhs_per_thread<VT, false, true>(res, lhs, rhs);
        } else if (transa && !transb) {
            gemm_blis_lhs_per_thread<VT, true, false>(res, lhs, rhs);
        } else {
            gemm_blis_lhs_per_thread<VT, true, true>(res, lhs, rhs);
        }
    }
};
