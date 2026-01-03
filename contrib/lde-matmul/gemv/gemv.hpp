#pragma once

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

extern "C" {
void generic_mat_mul(DenseMatrix<double> *&res, const CSRMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                     DCTX(ctx));
}
