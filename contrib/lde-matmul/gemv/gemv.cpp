#include "gemv.hpp"

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <util/ErrorHandler.h>

#ifdef USE_PAPI
#include <papi.h>
#endif

extern "C" {
// ----------------------------------------------------------------------------
// gemv
// ----------------------------------------------------------------------------
void gemv_optimized__DenseMatrix_double__DenseMatrix_double__DenseMatrix_double(DenseMatrix<double> **res,
                                                                                const DenseMatrix<double> *mat,
                                                                                const DenseMatrix<double> *vec, int kId,
                                                                                DCTX(ctx)) {

    try {
#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_begin("gemv_double");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemv_optimized<DenseMatrix<double>, DenseMatrix<double>, DenseMatrix<double>>(*res, mat, vec, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_end("gemv_double");
#endif

    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}
void gemv_optimized__DenseMatrix_float__DenseMatrix_float__DenseMatrix_float(DenseMatrix<float> **res,
                                                                             const DenseMatrix<float> *mat,
                                                                             const DenseMatrix<float> *vec, int kId,
                                                                             DCTX(ctx)) {
    try {
#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_begin("gemv_float");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemv_optimized<DenseMatrix<float>, DenseMatrix<float>, DenseMatrix<float>>(*res, mat, vec, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_end("gemv_float");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void gemv_optimized__DenseMatrix_int8_t__DenseMatrix_int8_t__DenseMatrix_int8_t(DenseMatrix<int8_t> **res,
                                                                                const DenseMatrix<int8_t> *mat,
                                                                                const DenseMatrix<int8_t> *vec, int kId,
                                                                                DCTX(ctx)) {
    try {
#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_begin("gemv_int8");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemv_optimized<DenseMatrix<int8_t>, DenseMatrix<int8_t>, DenseMatrix<int8_t>>(*res, mat, vec, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_end("gemv_int8");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void gemv_optimized__DenseMatrix_int32_t__DenseMatrix_int32_t__DenseMatrix_int32_t(DenseMatrix<int32_t> **res,
                                                                                   const DenseMatrix<int32_t> *mat,
                                                                                   const DenseMatrix<int32_t> *vec,
                                                                                   int kId, DCTX(ctx)) {
    try {
#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_begin("gemv_int32");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemv_optimized<DenseMatrix<int32_t>, DenseMatrix<int32_t>, DenseMatrix<int32_t>>(*res, mat, vec, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_end("gemv_int32");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void gemv_optimized__DenseMatrix_int64_t__DenseMatrix_int64_t__DenseMatrix_int64_t(DenseMatrix<int64_t> **res,
                                                                                   const DenseMatrix<int64_t> *mat,
                                                                                   const DenseMatrix<int64_t> *vec,
                                                                                   int kId, DCTX(ctx)) {
    try {
#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_begin("gemv_int64");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemv_optimized<DenseMatrix<int64_t>, DenseMatrix<int64_t>, DenseMatrix<int64_t>>(*res, mat, vec, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_end("gemv_int64");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}
}
