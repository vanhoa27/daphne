#include "syrk.h"

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include <iostream>

#if USE_PAPI
#include <papi.h>
#endif

extern "C" {
// Performs the operation t(A) @ A if transLeft is true; or A @ t(A), otherwise.
void syrkFloat(DenseMatrix<float> *&res, const DenseMatrix<float> *arg, bool transLeft, DCTX(ctx)) {
#if USE_PAPI
    // if (ctx->getUserConfig().enable_profiling) {
    PAPI_hl_region_begin("syrk");
    // }
#endif

    if (res == nullptr) {
        res = DataObjectFactory::create<DenseMatrix<float>>(arg->getNumRows(), arg->getNumRows(), true);
    }

    if (!transLeft) {
#if USE_PAPI
        // if (ctx->getUserConfig().enable_profiling) {
        PAPI_hl_region_end("syrk");
        // }
#endif

        throw std::runtime_error("transLeft == false, not implemented yet");
    }

    // A @ t(A), a x b @ b x a > a a
    for (size_t i = 0; i < arg->getNumRows(); i++) {
        for (size_t j = 0; j < arg->getNumRows(); j++) {
            // std::cerr << "working on row (" << i << ", " << j << ")" << std::endl;
            float sum = 0.0;
            // plan for SIMD
            // acc - 8xf32 -> __m256 < fill with zero (splat)
            // for i, j in star(range(rows), range(rows)):
            //     for col in range(cols, step=8):
            //         acc += arg[i][col:col+8] * arg[j][col:col+8]

            for (size_t col = 0; col < arg->getNumCols(); col++) {
                // _mm256_add_ps
                sum += arg->get(i, col) * arg->get(j, col);
            }

            res->set(i, j, sum);
        }
    }

#if USE_PAPI
    // if (ctx->getUserConfig().enable_profiling) {
    PAPI_hl_region_end("syrk");
    // }
#endif

    // void syrkFloat(DenseMatrix<float> *&res, const DenseMatrix<float> *arg, CTX(ctx)) {
    std::cerr << "syrk(" << res << ", " << arg << "[" << arg->getNumRows() << ", " << arg->getNumCols() << "]" << ", "
              << transLeft << ", " << ctx << ")" << std::endl;
}
}
