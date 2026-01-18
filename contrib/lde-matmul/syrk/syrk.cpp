#include "syrk.h"

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include <iostream>

#if USE_PAPI
#include <papi.h>
#endif

extern "C" {
// Performs the operation t(A) @ A if transLeft is true; or A @ t(A), otherwise.
void syrkFloat(DenseMatrix<float> *&res, const DenseMatrix<float> *arg, bool transLeft, int kId, DCTX(ctx)) {
#if USE_PAPI
    if (ctx->getUserConfig().enable_profiling)
        PAPI_hl_region_begin("syrk");
#endif

    const size_t numRows = arg->getNumRows();
    const size_t numCols = arg->getNumCols();

    size_t resDim = transLeft ? numCols : numRows;
    size_t innerDim = transLeft ? numRows : numCols;

    if (res == nullptr) {
        res = DataObjectFactory::create<DenseMatrix<float>>(resDim, resDim, true);
    }

    if (!transLeft) {
#if USE_PAPI
        if (ctx->getUserConfig().enable_profiling)
            PAPI_hl_region_end("syrk");
#endif

        throw std::runtime_error("transLeft == false, not implemented yet");
    }

    // A @ t(A), a x b @ b x a > a a
    for (size_t i = 0; i < resDim; i++) {
        for (size_t j = 0; j < resDim; j++) {
            // std::cerr << "working on row (" << i << ", " << j << ")" << std::endl;
            float sum = 0.0;
            // plan for SIMD
            // acc - 8xf32 -> __m256 < fill with zero (splat)
            // for i, j in star(range(rows), range(rows)):
            //     for col in range(cols, step=8):
            //         acc += arg[i][col:col+8] * arg[j][col:col+8]

            for (size_t row = 0; row < innerDim; row++) {
                // _mm256_add_ps
                sum += arg->get(row, i) * arg->get(row, j);
            }

            res->set(i, j, sum);
        }
    }

#if USE_PAPI
    if (ctx->getUserConfig().enable_profiling)
        PAPI_hl_region_end("syrk");
#endif

    // void syrkFloat(DenseMatrix<float> *&res, const DenseMatrix<float> *arg, CTX(ctx)) {
    std::cerr << "syrk(" << res << ", " << arg << "[" << arg->getNumRows() << ", " << arg->getNumCols() << "]" << ", "
              << transLeft << ", " << ctx << ")" << std::endl;
}
}
