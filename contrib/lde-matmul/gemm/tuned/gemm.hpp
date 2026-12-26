#pragma once

#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include <stdexcept>

#include "core/gemm_core.hpp"

namespace gemm_tuned {

template <typename VT>
void gemm(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, bool transa, bool transb) {
    const size_t rows = transa ? lhs->getNumCols() : lhs->getNumRows();
    const size_t cols = transb ? rhs->getNumRows() : rhs->getNumCols();
    const size_t innersLhs = transa ? lhs->getNumRows() : lhs->getNumCols();
    const size_t innersRhs = transb ? rhs->getNumCols() : rhs->getNumRows();

    if (innersLhs != innersRhs)
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");

    if (res == nullptr)
        res = DataObjectFactory::create<DenseMatrix<VT>>(rows, cols, false);

    run(Problem<VT>{rows, cols, innersLhs, lhs->getValues(), lhs->getRowSkip(), transa, rhs->getValues(),
                    rhs->getRowSkip(), transb, res->getValues(), res->getRowSkip()});
}

} // namespace gemm_tuned
