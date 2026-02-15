#include "gemm.hpp"
#include <cstdint>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <util/ErrorHandler.h>

#ifdef USE_PAPI
#include <papi.h>
#endif

#ifdef USE_PAPI
#define INSTANTIATE_GEMM(VT)                                                                                           \
    void gemm_optimized__DenseMatrix_##VT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs,                           \
                                          const DenseMatrix<VT> *rhs, bool transa, bool transb, int kId, DCTX(ctx)) {  \
        try {                                                                                                          \
            if (ctx->getUserConfig().enable_profiling)                                                                 \
                PAPI_hl_region_begin("gemm_##VT##");                                                                   \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            MatMulGeneric<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>>::apply(res, lhs, rhs, transa, transb,     \
                                                                                    ctx);                              \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
            if (ctx->getUserConfig().enable_profiling)                                                                 \
                PAPI_hl_region_end("gemm_##VT##");                                                                     \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }
#else
#define INSTANTIATE_GEMM(VT)                                                                                           \
    void gemm_optimized__DenseMatrix_##VT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs,                           \
                                          const DenseMatrix<VT> *rhs, bool transa, bool transb, int kId, DCTX(ctx)) {  \
        try {                                                                                                          \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            MatMulGeneric<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>>::apply(res, lhs, rhs, transa, transb,     \
                                                                                    ctx);                              \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }
#endif

extern "C" {
INSTANTIATE_GEMM(uint8_t)
INSTANTIATE_GEMM(uint32_t)
INSTANTIATE_GEMM(uint64_t)

INSTANTIATE_GEMM(int8_t)
INSTANTIATE_GEMM(int32_t)
INSTANTIATE_GEMM(int64_t)

INSTANTIATE_GEMM(float)
INSTANTIATE_GEMM(double)
}
