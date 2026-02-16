#include "syrk.hpp"

#include <cstdint>
#include <stdfloat>

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <util/ErrorHandler.h>

#if USE_PAPI
#include <papi.h>
#endif

#ifdef USE_PAPI
#define INSTANTIATE_SYRK(VT)                                                                                           \
    void syrk_optimized__DenseMatrix_##VT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *arg, bool transLeft, int kId,  \
                                          DCTX(ctx)) {                                                                 \
        try {                                                                                                          \
            if (ctx->getUserConfig().enable_profiling)                                                                 \
                PAPI_hl_region_begin("syrk_##VT##");                                                                   \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            SyrkOptimized<DenseMatrix<VT>>::apply(res, arg, transLeft, ctx);                                           \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
            if (ctx->getUserConfig().enable_profiling)                                                                 \
                PAPI_hl_region_end("syrk_##VT##");                                                                     \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }
#else
#define INSTANTIATE_SYRK(VT)                                                                                           \
    void syrk_optimized__DenseMatrix_##VT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *arg, bool transLeft, int kId,  \
                                          DCTX(ctx)) {                                                                 \
        try {                                                                                                          \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            SyrkOptimized<DenseMatrix<VT>>::apply(res, arg, transLeft, ctx);                                           \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }
#endif

// For all normal fixed width integer types, except uint16_t and int16_t which are not supported by DenseMatrix
extern "C" {
INSTANTIATE_SYRK(uint8_t)
INSTANTIATE_SYRK(uint32_t)
INSTANTIATE_SYRK(uint64_t)

INSTANTIATE_SYRK(int8_t)
INSTANTIATE_SYRK(int32_t)
INSTANTIATE_SYRK(int64_t)

// For all primary floating point types
// NOTE: we can't use Fixed width floating-point types as they are only in c++ 23 and Daphne is on c++ 20
INSTANTIATE_SYRK(float)
INSTANTIATE_SYRK(double)
}
