#include "gemm.hpp"
#include <cstdint>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <util/ErrorHandler.h>

#ifdef USE_PAPI
#include <papi.h>
#define GEMM_PAPI_BEGIN(name)                                                                                          \
    if (ctx->getUserConfig().enable_profiling)                                                                         \
        PAPI_hl_region_begin(name);
#define GEMM_PAPI_END(name)                                                                                            \
    if (ctx->getUserConfig().enable_profiling)                                                                         \
        PAPI_hl_region_end(name);
#else
#define GEMM_PAPI_BEGIN(name)
#define GEMM_PAPI_END(name)
#endif

// Symbol names are the kernelFuncName entries kernel-gen.py writes for the
// tuned technique: keep both in sync.
#define DEFINE_GEMM_TUNED_KERNEL(VT)                                                                                   \
    void gemm_tuned__DenseMatrix_##VT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs,   \
                                      bool transa, bool transb, int kId, DCTX(ctx)) {                                  \
        try {                                                                                                          \
            GEMM_PAPI_BEGIN("gemm_tuned_" #VT)                                                                         \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            gemm_tuned::gemm<VT>(res, lhs, rhs, transa, transb);                                                       \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
            GEMM_PAPI_END("gemm_tuned_" #VT)                                                                           \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }

extern "C" {
DEFINE_GEMM_TUNED_KERNEL(uint8_t)
DEFINE_GEMM_TUNED_KERNEL(uint32_t)
DEFINE_GEMM_TUNED_KERNEL(uint64_t)

DEFINE_GEMM_TUNED_KERNEL(int8_t)
DEFINE_GEMM_TUNED_KERNEL(int32_t)
DEFINE_GEMM_TUNED_KERNEL(int64_t)

DEFINE_GEMM_TUNED_KERNEL(float)
DEFINE_GEMM_TUNED_KERNEL(double)
}
