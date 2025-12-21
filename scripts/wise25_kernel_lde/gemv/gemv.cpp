#include "gemv.hpp"

extern "C" {
void generic_mat_mul(DenseMatrix<double> *&res, const CSRMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                     DaphneContext *ctx) {
}
}
