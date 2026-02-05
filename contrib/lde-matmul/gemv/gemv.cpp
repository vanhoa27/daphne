#include "gemv.hpp"

#include <cstdint>
#include <stdfloat>

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <util/ErrorHandler.h>

#if USE_PAPI
#include <papi.h>
#endif

#ifdef USE_PAPI
#define INSTANTIATE_GEMV(VT)                                                                                           \
    void gemv_optimized__DenseMatrix_##VT##__DenseMatrix_##VT##__DenseMatrix_##VT(                                     \
        DenseMatrix<VT> **res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec, int kId, DCTX(ctx)) {           \
        try {                                                                                                          \
            if (ctx->getUserConfig().enable_profiling)                                                                 \
                PAPI_hl_region_begin("gemv_##VT##");                                                                   \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            gemv_optimized<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>>(*res, mat, vec, ctx);                    \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
            if (ctx->getUserConfig().enable_profiling)                                                                 \
                PAPI_hl_region_end("gemv_##VT##");                                                                     \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }
#else
#define INSTANTIATE_GEMV(VT)                                                                                           \
    void gemv_optimized__DenseMatrix_##VT##__DenseMatrix_##VT##__DenseMatrix_##VT(                                     \
        DenseMatrix<VT> **res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec, int kId, DCTX(ctx)) {           \
        try {                                                                                                          \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            gemv_optimized<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>>(*res, mat, vec, ctx);                    \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }
#endif

// For all normal fixed width integer types, except uint16_t and int16_t which are not supported by DenseMatrix
extern "C" {
INSTANTIATE_GEMV(uint8_t)
INSTANTIATE_GEMV(uint32_t)
INSTANTIATE_GEMV(uint64_t)

INSTANTIATE_GEMV(int8_t)
INSTANTIATE_GEMV(int32_t)
INSTANTIATE_GEMV(int64_t)

// For all primary floating point types
// NOTE: we can't use Fixed width floating-point types as they are only in c++ 23 and Daphne is on c++ 20
INSTANTIATE_GEMV(float)
INSTANTIATE_GEMV(double)
}
