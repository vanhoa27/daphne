#include "gemm.hpp"
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#if USE_PAPI
#include <papi.h>
#endif

extern "C" {
void generic_mat_mul(DenseMatrix<double> *&res, const DenseMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                     bool transa, bool transb, DCTX(ctx)) {
#if USE_PAPI
    PAPI_hl_region_begin("gemm-f64");
#endif

    generic_mat_mul_basic<double>(res, lhs, rhs, transa, transb, ctx);

#if USE_PAPI
    PAPI_hl_region_end("gemm-f64");
#endif
}
}
