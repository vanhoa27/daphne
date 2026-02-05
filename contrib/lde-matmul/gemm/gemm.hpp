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

        // case 
        // NN -> MKN
        // NT -> MNK
        // TN -> 
        // TT -> NKM
        if (!transa && !transb) { // TT
            generic_mat_mul_NN<VT>(res, lhs, rhs);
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

    const auto *valuesLhs = lhs->getValues();
    const auto *valuesRhs = rhs->getValues();

    auto *valuesRes = res->getValues();
    memset(valuesRes, VT(0), sizeof(VT) * M * N);

    for (size_t m{0}; m < M; ++m) {
        for (size_t k{0}; k < K; ++k) {
            for (size_t n{0}; n < N; ++n) {
                valuesRes[m * N + n] += 
                    valuesLhs[m * K + k] * valuesRhs[k * N + n];
            }
        }
    }
}

template <class VT>
inline void generic_mat_mul_NT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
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

// this case has by far the worst cache locality
// Access to lhs, rhs is bad, perhaps look for different loop order
template <class VT>
inline void generic_mat_mul_TN(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(K, N), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumCols();
    const size_t K = rhs->getNumRows();

    auto *valuesLhs = lhs->getValues();
    auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            for (size_t k{0}; k < K; ++k) {
                // lhs(k, m) -> 
                // rhs(k, n) ->
                acc += valuesLhs[k * M + m] * valuesRhs[k * N + n];
            }
            // res[m, n]
            valuesRes[m * N + n] = acc;
        }
    }
}

template <class VT>
inline void generic_mat_mul_TT(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs) {
    // phy.: lhs(K, M), rhs(N, K), res(M, N)
    // log.: lhs(M, K), rhs(K, N), res(M, N)

    const size_t M = lhs->getNumCols();
    const size_t N = rhs->getNumRows();
    const size_t K = rhs->getNumCols();

    auto *valuesLhs = lhs->getValues();
    auto *valuesRhs = rhs->getValues();
    auto *valuesRes = res->getValues();

    for (size_t m{0}; m < M; ++m) {
        for (size_t n{0}; n < N; ++n) {
            VT acc{0};
            for (size_t k{0}; k < K; ++k) {
                acc += valuesLhs[k * M + m] * valuesRhs[n * K + k]; 
            }
            valuesRes[m * N + n] = acc;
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
