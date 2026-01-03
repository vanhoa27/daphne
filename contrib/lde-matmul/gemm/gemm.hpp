#pragma once
#include <iostream>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <stdexcept>

class DaphneContext;

template <class VT>
void generic_mat_mul_temp(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, bool transa,
                          bool transb, DCTX(ctx)) {

    std::cout << "Naive GEMM called!\n";

    const size_t cols = lhs->getNumCols();
    const size_t rows = rhs->getNumRows();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    const size_t inners = lhs->getNumCols();
    const size_t innersLhs = rhs->getNumRows();

    if (inners != innersLhs) {
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
    }

    if (res == nullptr)
        res = DataObjectFactory::create<DenseMatrix<double>>(rows, cols, true);

    auto *valuesRes = res->getValues();
    // memset(valuesRes, double(0), sizeof(double) * rows * cols);

    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
            VT acc{};
            for (int inner = 0; inner < inners; inner++) {
                acc += valuesLhs[row * cols + inner] * valuesRhs[inner * cols + col];
            }
            valuesRes[row * cols + col] = acc;
        }
    }
}
