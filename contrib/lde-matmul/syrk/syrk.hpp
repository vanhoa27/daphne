#pragma once

#include <iostream>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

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
        const size_t resDim = transLeft ? numCols : numRows;
        const size_t innerDim = transLeft ? numRows : numCols;

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<VT>>(resDim, resDim, false);

        if (!transLeft)
            throw std::runtime_error("transLeft == false, not implemented yet");

        const VT *values = arg->getValues();
        const size_t row_skip = arg->getRowSkip();

        VT *res_values = res->getValues();
        const size_t res_skip = res->getRowSkip();

        ctx->logger->info("syrk(A[{},{}], {})", numRows, numCols, transLeft);

        // A @ t(A), a x b @ b x a > a a
        for (size_t i = 0; i < resDim; i++) {
            for (size_t j = 0; j < resDim; j++) {
                VT sum = 0;

                // plan for SIMD
                // acc - 8xf32 -> __m256 < fill with zero (splat)
                // for i, j in star(range(rows), range(rows)):
                //     for col in range(cols, step=8):
                //         acc += arg[i][col:col+8] * arg[j][col:col+8]

                for (size_t row = 0; row < innerDim; row++) {
                    // _mm256_add_ps
                    sum += values[row * row_skip + i] * values[row * row_skip + j];
                }

                res_values[res_skip * i + j] = sum;
            }
        }
    }
};
