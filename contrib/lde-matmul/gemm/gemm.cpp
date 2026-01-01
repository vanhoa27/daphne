#include <iostream>
#include <runtime/local/datastructures/DenseMatrix.h>
#include "gemm.h"


extern "C" {
void generic_mat_mul(DenseMatrix<double> *&res, const DenseMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                     bool transa, bool transb, DaphneContext *ctx) {
    generic_mat_mul_temp<double>(res, lhs, rhs, transa, transb, ctx);
}
}
