#pragma once
#include <runtime/local/datastructures/DenseMatrix.h>
#include <stdexcept>
#include <iostream>

class DaphneContext;

template <class VT>
void generic_mat_mul_temp(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, bool transa,
                          bool transb, DaphneContext *ctx) {

    std::cout << "Naive GEMM called!\n";

    const size_t rows = rhs->getNumRows();
    const size_t cols = lhs->getNumCols();

    if (res == nullptr)
        res = DataObjectFactory::create<DenseMatrix<double>>(rows, cols, false);

    auto *valueRes = res->getValues();
}
