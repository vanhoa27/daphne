#include "gemm.hpp"
#include <cstdint>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <util/ErrorHandler.h>

#ifdef USE_PAPI
#include <papi.h>
#endif

extern "C" {

void generic_mat_mul_float(DenseMatrix<float> *&res, const DenseMatrix<float> *lhs, const DenseMatrix<float> *rhs,
                            bool transa, bool transb, int kId, DCTX(ctx)) {
    try {
#ifdef USE_PAPI
        PAPI_hl_region_begin("gemm-f32");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemm_generic<DenseMatrix<float>, DenseMatrix<float>, DenseMatrix<float>>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        PAPI_hl_region_end("gemm-f32");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}


void generic_mat_mul_double(DenseMatrix<double> *&res, const DenseMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                            bool transa, bool transb, int kId, DCTX(ctx)) {
    try {
#ifdef USE_PAPI
        PAPI_hl_region_begin("gemm-f64");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemm_generic<DenseMatrix<double>, DenseMatrix<double>, DenseMatrix<double>>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        PAPI_hl_region_end("gemm-f64");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void generic_mat_mul_int32(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *lhs, const DenseMatrix<int32_t> *rhs,
                           bool transa, bool transb, int kId, DCTX(ctx)) {
    try {
#ifdef USE_PAPI
        PAPI_hl_region_begin("gemm-si32");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemm_generic<DenseMatrix<int32_t>, DenseMatrix<int32_t>, DenseMatrix<int32_t>>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        PAPI_hl_region_end("gemm-si32");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void generic_mat_mul_int64(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *lhs, const DenseMatrix<int64_t> *rhs,
                           bool transa, bool transb, int kId, DCTX(ctx)) {

    try {
#ifdef USE_PAPI
        PAPI_hl_region_begin("gemm-si64");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemm_generic<DenseMatrix<int64_t>, DenseMatrix<int64_t>, DenseMatrix<int64_t>>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        PAPI_hl_region_end("gemm-si64");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}


void generic_mat_mul_uint32(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *lhs, const DenseMatrix<uint32_t> *rhs,
                           bool transa, bool transb, int kId, DCTX(ctx)) {

    try {
#ifdef USE_PAPI
        PAPI_hl_region_begin("gemm-ui32");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemm_generic<DenseMatrix<uint32_t>, DenseMatrix<uint32_t>, DenseMatrix<uint32_t>>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        PAPI_hl_region_end("gemm-ui32");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void generic_mat_mul_uint64(DenseMatrix<uint64_t> *&res, const DenseMatrix<uint64_t> *lhs, const DenseMatrix<uint64_t> *rhs,
                           bool transa, bool transb, int kId, DCTX(ctx)) {

    try {
#ifdef USE_PAPI
        PAPI_hl_region_begin("gemm-ui64");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        gemm_generic<DenseMatrix<uint64_t>, DenseMatrix<uint64_t>, DenseMatrix<uint64_t>>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#ifdef USE_PAPI
        PAPI_hl_region_end("gemm-ui64");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

}
