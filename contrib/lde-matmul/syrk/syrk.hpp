#pragma once

#include <iostream>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include "blis_syrk.hpp"

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************
template <class DT> struct SyrkOptimized {
    static void apply(DT *&res, const DT *lhs, bool transLeft, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************
template <class DT> void syrk_optimized(DT *&res, const DT *arg, bool transLeft, DCTX(ctx)) {
    SyrkOptimized<DT>::apply(res, arg, transLeft, ctx);
}

// ----------------------------------------------------------------------------
// DenseMatrix <- DenseMatrix
// ----------------------------------------------------------------------------
template <typename VT> struct SyrkOptimized<DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, const DenseMatrix<VT> *arg, bool transLeft, DCTX(ctx)) {
        const size_t numRows = arg->getNumRows();
        const size_t numCols = arg->getNumCols();
        const size_t n = transLeft ? numCols : numRows;
        const size_t k = transLeft ? numRows : numCols;

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<VT>>(n, n, false);

        auto *valuesRes = res->getValues();
        const auto *valuesArg = arg->getValues();

        const size_t lda = arg->getRowSkip();
        const size_t ldc = res->getRowSkip();

        if (transLeft) // t(A) @ A
            generic_syrk<VT, true>(valuesRes, valuesArg, n, k, lda, ldc);
        else // A @ t(A)
            generic_syrk<VT, false>(valuesRes, valuesArg, n, k, lda, ldc);
    }
};
