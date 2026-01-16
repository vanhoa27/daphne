#include "gemm.hpp"
#include <cstdint>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <util/ErrorHandler.h>

#if USE_PAPI
#include <papi.h>
#endif

extern "C" {
void generic_mat_mul_double(DenseMatrix<double> *&res, const DenseMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                            bool transa, bool transb, int kId, DCTX(ctx)) {
    try {
#if USE_PAPI
        PAPI_hl_region_begin("gemm-f64");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        generic_mat_mul_basic<double>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#if USE_PAPI
        PAPI_hl_region_end("gemm-f64");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void generic_mat_mul_int32(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *lhs, const DenseMatrix<int32_t> *rhs,
                           bool transa, bool transb, int kId, DCTX(ctx)) {
    try {
#if USE_PAPI
        PAPI_hl_region_begin("gemm-i32");
#endif

        generic_mat_mul_basic<int32_t>(res, lhs, rhs, transa, transb, ctx);

#if USE_PAPI
        PAPI_hl_region_end("gemm-i32");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}

void generic_mat_mul_int64(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *lhs, const DenseMatrix<int64_t> *rhs,
                           bool transa, bool transb, int kId, DCTX(ctx)) {

    try {
#if USE_PAPI
        PAPI_hl_region_begin("gemm-i64");
#endif

        if (ctx->getUserConfig().enable_statistics)
            ctx->startKernelTimer(kId);
        generic_mat_mul_basic<int64_t>(res, lhs, rhs, transa, transb, ctx);
        if (ctx->getUserConfig().enable_statistics)
            ctx->stopKernelTimer(kId);

#if USE_PAPI
        PAPI_hl_region_end("gemm-i64");
#endif
    } catch (std::exception &e) {
        throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));
    }
}
}
