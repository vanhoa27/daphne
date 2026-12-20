#pragma once
#include <omp.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <stdexcept>
#include <string>

// IWYU pragma: begin_exports
#include "gemm_blis_macro_kernel.hpp"
#include "gemm_ladder_NN.hpp"
#include "gemm_ladder_NT.hpp"
#include "gemm_ladder_TN.hpp"
#include "gemm_ladder_TT.hpp"
// IWYU pragma: end_exports

template <typename VT>
using GemmVariantFn = void (*)(DenseMatrix<VT> *&, const DenseMatrix<VT> *, const DenseMatrix<VT> *);

// One technique, one variant per transpose combination. A missing one is
// nullptr and is rejected at call time rather than silently falling back to
// another technique, since a benchmark row must measure what its name says.
template <typename VT> struct GemmTechnique {
    const char *name;
    GemmVariantFn<VT> nn, nt, tn, tt;
};

namespace gemm_baseline {

template <typename VT>
constexpr GemmTechnique<VT> naive{"naive", gemm_naive_NN<VT>, gemm_naive_NT<VT>, gemm_naive_TN<VT>,
                                  gemm_naive_TT<VT>};

template <typename VT>
constexpr GemmTechnique<VT> naive_simd{"naive_simd", gemm_naive_simd_NN<VT>, gemm_naive_simd_NT<VT>,
                                       gemm_naive_simd_TN<VT>, gemm_naive_simd_TT<VT>};

template <typename VT>
constexpr GemmTechnique<VT> unrolled{"unrolled", gemm_unrolled_NN<VT>, gemm_unrolled_NT<VT>,
                                     gemm_unrolled_TN<VT>, gemm_unrolled_TT<VT>};

template <typename VT>
constexpr GemmTechnique<VT> reordered{"reordered", gemm_reordered_NN<VT>, gemm_reordered_NT<VT>,
                                      gemm_reordered_TN<VT>, gemm_reordered_TT<VT>};

template <typename VT>
constexpr GemmTechnique<VT> ktiled{"ktiled", gemm_ktiled_NN<VT>, gemm_ktiled_NT<VT>,
                                   gemm_ktiled_TN<VT>, gemm_ktiled_TT<VT>};

template <typename VT>
constexpr GemmTechnique<VT> tiled_omp{"tiled_omp", gemm_tiled_omp_NN<VT>, gemm_tiled_omp_NT<VT>, gemm_tiled_omp_TN<VT>,
                                      gemm_tiled_omp_TT<VT>};

template <typename VT>
constexpr GemmTechnique<VT> blis_lhs_per_thread{
    "blis_lhs_per_thread", gemm_blis_lhs_per_thread<VT, false, false>, gemm_blis_lhs_per_thread<VT, false, true>,
    gemm_blis_lhs_per_thread<VT, true, false>, gemm_blis_lhs_per_thread<VT, true, true>};

template <typename VT>
constexpr GemmTechnique<VT> blis_lhs_shared{
    "blis_lhs_shared", gemm_blis_lhs_shared<VT, false, false>, gemm_blis_lhs_shared<VT, false, true>,
    gemm_blis_lhs_shared<VT, true, false>, gemm_blis_lhs_shared<VT, true, true>};

// What the unsuffixed `gemm_optimized` kernel runs.
template <typename VT> constexpr const GemmTechnique<VT> &optimized = blis_lhs_per_thread<VT>;

} // namespace gemm_baseline

template <typename VT>
void gemm_dispatch(const GemmTechnique<VT> &technique, DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs,
                   const DenseMatrix<VT> *rhs, bool transa, bool transb) {
    const size_t rows = transa ? lhs->getNumCols() : lhs->getNumRows();
    const size_t cols = transb ? rhs->getNumRows() : rhs->getNumCols();
    const size_t innersLhs = transa ? lhs->getNumRows() : lhs->getNumCols();
    const size_t innersRhs = transb ? rhs->getNumCols() : rhs->getNumRows();

    if (innersLhs != innersRhs)
        throw std::runtime_error("Gemm - #cols of matA and #rows of matB must be the same");

    const GemmVariantFn<VT> variant = transa ? (transb ? technique.tt : technique.tn)
                                             : (transb ? technique.nt : technique.nn);
    // Checked before allocating so a rejected call leaves res untouched.
    if (variant == nullptr)
        throw std::runtime_error(std::string("Gemm - technique '") + technique.name + "' has no " +
                                 (transa ? "T" : "N") + (transb ? "T" : "N") + " variant");

    if (res == nullptr)
        res = DataObjectFactory::create<DenseMatrix<VT>>(rows, cols, false);

    variant(res, lhs, rhs);
}
