#pragma once
// #include <iostream>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <stdexcept>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs> struct MatMulGeneric {
    static void apply(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, bool transa, bool transb, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs>
void gemm_generic(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, bool transa, bool transb, DCTX(ctx)) {
    MatMulGeneric<DTRes, DTLhs, DTRhs>::apply(res, lhs, rhs, transa, transb, ctx);
}

// ****************************************************************************
// Fit in cache heuristic helper function
// ****************************************************************************

template <class VT> inline bool fits_in_cache(const size_t M, const size_t N, const size_t K) {
    const size_t lhs_size = M * K * sizeof(VT);
    const size_t rhs_size = K * N * sizeof(VT);
    const size_t res_size = M * N * sizeof(VT);

    constexpr size_t L2_CACHE_SIZE = 3 * 1024 * 1024;

    return (lhs_size + rhs_size + res_size) < L2_CACHE_SIZE;
}

// ----------------------------------------------------------------------------
// DenseMatrix <- DenseMatrix, DenseMatrix
// ----------------------------------------------------------------------------

template <typename VT> struct MatMulGeneric<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, bool transa,
                      bool transb, DCTX(ctx)) {

        const size_t rows = transa ? lhs->getNumCols() : lhs->getNumRows();
        const size_t cols = transb ? rhs->getNumRows() : rhs->getNumCols();
        const size_t innersLhs = transa ? lhs->getNumRows() : lhs->getNumCols();
        const size_t innersRhs = transb ? rhs->getNumCols() : rhs->getNumRows();

        if (innersLhs != innersRhs) {
            throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
        }

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<VT>>(rows, cols, false);

        // auto *valuesRes = res->getValues();
        // memset(valuesRes, VT(0), sizeof(VT) * rows * cols);

        // TODO: implement
        if (transa && transb) {
            throw std::runtime_error("transa && transb not implemented yet!");
        } else if (transa && !transb) {
            // plan: iterate over the rows of B first, followed by iterating over physical 
            // rows of A (logically A's cols)
            // throw std::runtime_error("transa && !transb not implemented yet!");
            generic_mat_mul_only_transa<VT>(res, lhs, rhs);
        } else if (!transa && transb) {
            generic_mat_mul_NT<VT>(res, lhs, rhs);
        } else if (transa && !transb) {
            generic_mat_mul_TN<VT>(res, lhs, rhs);
        } else {
            generic_mat_mul_TT<VT>(res, lhs, rhs);
        }
    }
};

template <class VT>
inline void generic_mat_mul_NN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(M, K), rhs(K, N), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)
    const size_t M = lhs->getNumRows();
    const size_t N = rhs->getNumCols();
    const size_t K = lhs->getNumCols();

    if (inners != innersRhs) {
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
    }

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();


    auto *valuesRes = res->getValues();
    memset(valuesRes, VT(0), sizeof(VT) * lhs_rows * rhs_cols);

    for (size_t row{0}; row < lhs_rows; ++row) {
        // size_t offset = row * rhs_cols;
        // memset(valuesRes + offset, VT(0), sizeof(VT) * rhs_cols);
        for (size_t inner{0}; inner < inners; ++inner) {
            for (size_t col{0}; col < rhs_cols; ++col) {
                valuesRes[row * rhs_cols + col] += 
                    valuesLhs[row * inners + inner] * valuesRhs[inner * rhs_cols + col];
            }
        }
    }
}

template <class VT>
inline void generic_mat_mul_only_transb(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // std::cout << "Called transb!\n";
    const size_t lhs_rows = lhs->getNumRows();
    const size_t rhs_rows = rhs->getNumRows();
    const size_t inners = lhs->getNumCols();
    const size_t innersRhs = rhs->getNumCols();

    if (inners != innersRhs) {
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
    }

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    // // TODO: maybe use this for readibility, but otherwise it doesn't matter really
    // const size_t lhs_rowskip = lhs->getRowSkip();
    // const size_t rhs_rowskip = rhs->getRowSkip();

    auto *valuesRes = res->getValues();

    for (size_t row{0}; row < lhs_rows; ++row) {
        for (size_t col{0}; col < rhs_rows; ++col) {
            VT acc{0};
            for (size_t inner{0}; inner < inners; ++inner) {
                acc += valuesLhs[row * inners + inner] * valuesRhs[col * innersRhs + inner];
            }
            valuesRes[row * rhs_rows + col] = acc;
        }
    }
}


template <class VT>
inline void generic_mat_mul_only_transa(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // std::cout << "Called transa!\n";
    // plan: iterate over the rows of B first, followed by iterating over physical 
    // rows of A (logically A's cols)
    
    const size_t inners = lhs->getNumRows();
    const size_t innersRhs = rhs->getNumRows();

    if (inners != innersRhs) {
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");
    }

    const size_t rhs_rows = rhs->getNumRows();
    const size_t lhs_rows = lhs->getNumRows();

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();

    for (size_t rhs_row{0}; rhs_row < rhs_rows; ++rhs_row) {
        for (size_t lhs_row{0}; lhs_row < lhs_rows; ++lhs_row) {
            VT acc{0};
            for (size_t inner{0}; inner < inners; ++inner) {
                acc += valuesRhs[rhs_row * inners + inner] * valuesLhs[lhs_rows * innersRhs + inner];
            }
            valuesRes[rhs_row * rhs_rows + lhs_row] = acc;
        }
    }

}

/*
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
                    valuesRes[row * cols + column] += valuesLhs[row * inners + inner] * valuesRhs[inner * cols +
column];
                }
            }
        }
    }
}
