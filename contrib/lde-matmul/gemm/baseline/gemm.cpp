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

// Symbol names are the kernelFuncName entries in matmulKernel-root.json, which
// kernel-gen.py writes from the same technique list: keep both in sync.
#define GEMM_TECHNIQUES(X, VT)                                                                                         \
    X(optimized, VT)                                                                                                   \
    X(naive, VT)                                                                                                       \
    X(naive_simd, VT)                                                                                                  \
    X(unrolled, VT)                                                                                                    \
    X(reordered, VT)                                                                                                   \
    X(ktiled, VT)                                                                                                      \
    X(tiled_omp, VT)                                                                                                   \
    X(blis_lhs_per_thread, VT)                                                                                         \
    X(blis_lhs_shared, VT)

#define DEFINE_GEMM_KERNEL(TECH, VT)                                                                                   \
    void gemm_##TECH##__DenseMatrix_##VT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs,                            \
                                         const DenseMatrix<VT> *rhs, bool transa, bool transb, int kId, DCTX(ctx)) {   \
        try {                                                                                                          \
            GEMM_PAPI_BEGIN("gemm_" #TECH "_" #VT)                                                                     \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->startKernelTimer(kId);                                                                            \
            gemm_dispatch(gemm_baseline::TECH<VT>, res, lhs, rhs, transa, transb);                                     \
            if (ctx->getUserConfig().enable_statistics)                                                                \
                ctx->stopKernelTimer(kId);                                                                             \
            GEMM_PAPI_END("gemm_" #TECH "_" #VT)                                                                       \
        } catch (std::exception & e) {                                                                                 \
            throw ErrorHandler::runtimeError(kId, e.what(), &(ctx->dispatchMapping));                                  \
        }                                                                                                              \
    }

#define INSTANTIATE_GEMM(VT) GEMM_TECHNIQUES(DEFINE_GEMM_KERNEL, VT)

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
