#pragma once
#include <runtime/local/datastructures/DenseMatrix.h>
#include <stdexcept>
#include <iostream>

class DaphneContext;

template <class VT>
void generic_mat_mul_temp(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, bool transa,
                          bool transb, DaphneContext *ctx) {

    const size_t rows = lhs->getNumRows();
    const size_t cols = rhs->getNumCols();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    const size_t inners = lhs->getNumCols();
    const size_t innersRhs = rhs->getNumRows();

    if (inners != innersRhs) {
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
    }

    if (res == nullptr)
        res = DataObjectFactory::create<DenseMatrix<double>>(rows, cols, true);

    auto *valuesRes = res->getValues();
    // memset(valuesRes, double(0), sizeof(double) * rows * cols);
    for (size_t row = 0; row < rows; ++row) {
        for (int inner = 0; inner < inners; ++inner) {
            for (size_t col = 0; col < cols; ++col) {
                valuesRes[row * cols + col] +=
                    valuesLhs[row * inners + inner] * valuesRhs[inner * cols + col];
            }
        }
    }
}
