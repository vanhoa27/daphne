#include "gemm.hpp"
#include <iostream>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

extern "C" {
void generic_mat_mul(DenseMatrix<double> *&res, const DenseMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                     DaphneContext *ctx, bool transa = false, bool transb = false) {
    generic_mat_mul_basic<double>(res, lhs, rhs, ctx, transa, transb);
}


void generic_mat_mul_tiling(DenseMatrix<double> *&res, const DenseMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                     DaphneContext *ctx, bool transa = false, bool transb = false) {
    generic_mat_mul_tiling<double>(res, lhs, rhs, ctx, transa, transb);
}

void naive_mat_mul_int32(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *lhs, const DenseMatrix<int32_t> *rhs,
                         DaphneContext *ctx, bool transa = false, bool transb = false) {
    generic_mat_mul_basic<int32_t>(res, lhs, rhs, ctx, transa, transb);
}
}
