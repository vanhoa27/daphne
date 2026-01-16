#include "gemv.hpp"

#include <stdexcept>

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <runtime/local/instrumentation/KernelInstrumentation.h>
#include <util/ErrorHandler.h>

extern "C" {
// ----------------------------------------------------------------------------
// gemv
// ----------------------------------------------------------------------------
void _gemv_optimized__DenseMatrix_double__DenseMatrix_double__DenseMatrix_double(DenseMatrix<double> **res,
                                                                                 const DenseMatrix<double> *mat,
                                                                                 const DenseMatrix<double> *vec,
                                                                                 int kId, DCTX(ctx)) {

    try {
        preKernelInstrumentation(kId, ctx);
        gemv_optimized<DenseMatrix<double>, DenseMatrix<double>, DenseMatrix<double>>(*res, mat, vec, ctx);
        postKernelInstrumentation(kId, ctx);
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}
void _gemv_optimized__DenseMatrix_float__DenseMatrix_float__DenseMatrix_float(DenseMatrix<float> **res,
                                                                              const DenseMatrix<float> *mat,
                                                                              const DenseMatrix<float> *vec, int kId,
                                                                              DCTX(ctx)) {
    try {
        preKernelInstrumentation(kId, ctx);
        gemv_optimized<DenseMatrix<float>, DenseMatrix<float>, DenseMatrix<float>>(*res, mat, vec, ctx);
        postKernelInstrumentation(kId, ctx);
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void _gemv_optimized__DenseMatrix_int32_t__DenseMatrix_int32_t__DenseMatrix_int32_t(DenseMatrix<int32_t> **res,
                                                                                    const DenseMatrix<int32_t> *mat,
                                                                                    const DenseMatrix<int32_t> *vec,
                                                                                    int kId, DCTX(ctx)) {
    try {
        preKernelInstrumentation(kId, ctx);
        gemv_optimized<DenseMatrix<int32_t>, DenseMatrix<int32_t>, DenseMatrix<int32_t>>(*res, mat, vec, ctx);
        postKernelInstrumentation(kId, ctx);
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void _gemv_optimized__DenseMatrix_int64_t__DenseMatrix_int64_t__DenseMatrix_int64_t(DenseMatrix<int64_t> **res,
                                                                                    const DenseMatrix<int64_t> *mat,
                                                                                    const DenseMatrix<int64_t> *vec,
                                                                                    int kId, DCTX(ctx)) {
    try {
        preKernelInstrumentation(kId, ctx);
        gemv_optimized<DenseMatrix<int64_t>, DenseMatrix<int64_t>, DenseMatrix<int64_t>>(*res, mat, vec, ctx);
        postKernelInstrumentation(kId, ctx);
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}
}
