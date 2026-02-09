#pragma once 

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "helper.hpp"

template <class VT>
inline void gemm_optimized_NT_1(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumRows();
    const size_t K = lhs->getNumCols();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            for (size_t k{0}; k < K; ++k) {
                acc += valuesLhs[m * K + k] * valuesRhs[n * K + k];
            }
            valuesRes[m * N + n] = acc;
        }
    }
}
