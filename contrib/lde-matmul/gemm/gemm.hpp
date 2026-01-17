#pragma once
#include <iostream>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <runtime/local/context/DaphneContext.h>
#include <stdexcept>

template <class VT>
inline void generic_mat_mul_basic(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs,
                                   bool transa, bool transb, DCTX(ctx)) {
    // std::cout << "Calling Naive Kernel!\n";
    // TODO: implement 
    if (transa) 
        throw std::runtime_error("transa not implemented yet");
    // TODO: implement
    // In this case it would make sense to not loop reorder and instead of transposing b, 
    // just treat B's rows as cols and vice versa
    if (transb)
        throw std::runtime_error("transb not implemented yet");

    const size_t rows = lhs->getNumRows();
    const size_t cols = rhs->getNumCols();

    const size_t inners = lhs->getNumCols();
    const size_t innersRhs = rhs->getNumRows();

    if (inners != innersRhs) {
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
    }

    // NOTE: depending on the dimension of the result matrix; row $times$ cols
    // call different implementations

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    if (res == nullptr)
        res = DataObjectFactory::create<DenseMatrix<VT>>(rows, cols, true);

    auto *valuesRes = res->getValues();
    // memset(valuesRes, 0, sizeof(VT) * rows * cols);

    for (size_t row = 0; row < rows; ++row) {
        for (size_t inner = 0; inner < inners; ++inner) {
            for (size_t col = 0; col < cols; ++col) {
                valuesRes[row * cols + col] += valuesLhs[row * inners + inner] * valuesRhs[inner * cols + col];
            }
        }
    }
}

// NOTE: testing out tiling, need much more testing for mutliple different cases to determine exact block size ...
// for now I just blocksize to 128
template <class VT>
inline void generic_mat_mul_tiling(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs,
                                bool transa, bool transb, DCTX(ctx)) {

    // std::cout << "called tiling kernel\n";
    // TODO: implement
    if (transa) 
        throw std::runtime_error("transa not implemented yet");
    // TODO: implement
    if (transb)
        throw std::runtime_error("transb not implemented yet");

    const size_t rows = lhs->getNumRows();
    const size_t cols = rhs->getNumCols();
    constexpr size_t tileSize = 128;

    const size_t inners = lhs->getNumCols();
    const size_t innersRhs = rhs->getNumRows();

    if (inners != innersRhs) {
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
    }

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    if (res == nullptr)
        res = DataObjectFactory::create<DenseMatrix<VT>>(rows, cols, true);

    auto *valuesRes = res->getValues();
    // memset(valuesRes, 0, sizeof(VT) * rows * cols);

    for (size_t innerTile = 0; innerTile < inners; innerTile += tileSize) {
        for (size_t row = 0; row < rows; row++) {
            // int innerTileEnd = innerTile + tileSize;
            size_t innerTileEnd = std::min(inners, innerTile + tileSize);

            for (size_t inner = innerTile; inner < innerTileEnd; inner++) {
                for (size_t column = 0; column < cols; column++) {
                    valuesRes[row * cols + column] += valuesLhs[row * inners + inner] * valuesRhs[inner * cols + column];
                }
            }
        }
    }
}
