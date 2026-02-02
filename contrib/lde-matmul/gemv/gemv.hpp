#pragma once

#include <format>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs> struct GemvOptimized {
    static void apply(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <class DTRes, class DTLhs, class DTRhs>
void gemv_optimized(DTRes *&res, const DTLhs *lhs, const DTRhs *rhs, DCTX(ctx)) {
    GemvOptimized<DTRes, DTLhs, DTRhs>::apply(res, lhs, rhs, ctx);
}

// ----------------------------------------------------------------------------
// DenseMatrix <- DenseMatrix, DenseMatrix
// ----------------------------------------------------------------------------

template <typename VT> struct GemvOptimized<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, const DenseMatrix<VT> *lhs, const DenseMatrix<VT> *rhs, DCTX(ctx)) {
        const size_t lhs_nr_row = lhs->getNumRows();
        const size_t lhs_nr_col = lhs->getNumCols();
        const size_t rhs_nr_row = rhs->getNumRows();
        const size_t rhs_nr_col = rhs->getNumCols();

        if (rhs_nr_col != 1)
            throw std::runtime_error(std::format("Rhs is not a vec: x[{}x{}]", rhs_nr_row, rhs_nr_col));

        // normally we would check nr of col of matrix == nr of row of vector
        // as we transpose we need to check: nr of row of matrix == nr of row of vector
        if (lhs_nr_row != rhs_nr_row)
            throw std::runtime_error(
                std::format("Gemv[A @ x] - #cols of matrix and #rows of vector must be the: matrix[{}x{}], vec[{}x{}]",
                            lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col));

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<VT>>(lhs_nr_col, 1, true);

        ctx->logger->info("gemv_optimized(A[{},{}], x[{},{}])", lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col);

        generic_gemv_optimized<VT>(res, lhs, rhs);
    }
};

template <class VT>
inline void generic_gemv_optimized(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {

    for (size_t mat_col{0}; mat_col < mat->getNumCols(); ++mat_col) {
        VT agg{0};
        for (size_t mat_row{0}; mat_row < mat->getNumRows(); ++mat_row) {
            const VT mv = mat->get(mat_row, mat_col);
            const VT vv = vec->get(mat_row, 0);
            agg += mv * vv;
        }

        res->set(mat_col, 0, agg);
    }
}
template <class VT>
inline void generic_gemv_optimized2(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    // reordering for better cache access
    for (size_t mat_row{0}; mat_row < mat->getNumRows(); ++mat_row) {
        const VT vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat->getNumCols(); ++mat_col) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
        }
    }
}

template <class VT>
inline void generic_gemv_optimized3(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 4); mat_col += 4) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 4)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

template <class VT>
inline void generic_gemv_optimized4(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];
        // This is the version for int64_t as it can only multiply 4
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 4); mat_col += 4) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 4)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

template <>
inline void generic_gemv_optimized4(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                    const DenseMatrix<int8_t> *vec) {

    const int8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *vec_values = vec->getValues();

    int8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int8_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 32); mat_col += 32) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
            res_values[mat_col + 4] += mat_values[mat_row * mat_skip + mat_col + 4] * vv;
            res_values[mat_col + 5] += mat_values[mat_row * mat_skip + mat_col + 5] * vv;
            res_values[mat_col + 6] += mat_values[mat_row * mat_skip + mat_col + 6] * vv;
            res_values[mat_col + 7] += mat_values[mat_row * mat_skip + mat_col + 7] * vv;
            res_values[mat_col + 8] += mat_values[mat_row * mat_skip + mat_col + 8] * vv;
            res_values[mat_col + 9] += mat_values[mat_row * mat_skip + mat_col + 9] * vv;
            res_values[mat_col + 10] += mat_values[mat_row * mat_skip + mat_col + 10] * vv;
            res_values[mat_col + 11] += mat_values[mat_row * mat_skip + mat_col + 11] * vv;
            res_values[mat_col + 12] += mat_values[mat_row * mat_skip + mat_col + 12] * vv;
            res_values[mat_col + 13] += mat_values[mat_row * mat_skip + mat_col + 13] * vv;
            res_values[mat_col + 14] += mat_values[mat_row * mat_skip + mat_col + 14] * vv;
            res_values[mat_col + 15] += mat_values[mat_row * mat_skip + mat_col + 15] * vv;
            res_values[mat_col + 16] += mat_values[mat_row * mat_skip + mat_col + 16] * vv;
            res_values[mat_col + 17] += mat_values[mat_row * mat_skip + mat_col + 17] * vv;
            res_values[mat_col + 18] += mat_values[mat_row * mat_skip + mat_col + 18] * vv;
            res_values[mat_col + 19] += mat_values[mat_row * mat_skip + mat_col + 19] * vv;
            res_values[mat_col + 20] += mat_values[mat_row * mat_skip + mat_col + 20] * vv;
            res_values[mat_col + 21] += mat_values[mat_row * mat_skip + mat_col + 21] * vv;
            res_values[mat_col + 22] += mat_values[mat_row * mat_skip + mat_col + 22] * vv;
            res_values[mat_col + 23] += mat_values[mat_row * mat_skip + mat_col + 23] * vv;
            res_values[mat_col + 24] += mat_values[mat_row * mat_skip + mat_col + 24] * vv;
            res_values[mat_col + 25] += mat_values[mat_row * mat_skip + mat_col + 25] * vv;
            res_values[mat_col + 26] += mat_values[mat_row * mat_skip + mat_col + 26] * vv;
            res_values[mat_col + 27] += mat_values[mat_row * mat_skip + mat_col + 27] * vv;
            res_values[mat_col + 28] += mat_values[mat_row * mat_skip + mat_col + 28] * vv;
            res_values[mat_col + 29] += mat_values[mat_row * mat_skip + mat_col + 29] * vv;
            res_values[mat_col + 30] += mat_values[mat_row * mat_skip + mat_col + 30] * vv;
            res_values[mat_col + 31] += mat_values[mat_row * mat_skip + mat_col + 31] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 32)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

template <>
inline void generic_gemv_optimized4(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                    const DenseMatrix<int32_t> *vec) {

    const int32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *vec_values = vec->getValues();

    int32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int32_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 8); mat_col += 8) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
            res_values[mat_col + 4] += mat_values[mat_row * mat_skip + mat_col + 4] * vv;
            res_values[mat_col + 5] += mat_values[mat_row * mat_skip + mat_col + 5] * vv;
            res_values[mat_col + 6] += mat_values[mat_row * mat_skip + mat_col + 6] * vv;
            res_values[mat_col + 7] += mat_values[mat_row * mat_skip + mat_col + 7] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 8)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

template <class VT>
inline void generic_gemv_optimized5(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    // reordering for better cache access
    for (size_t mat_row{0}; mat_row < mat->getNumRows(); ++mat_row) {
        const VT vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat->getNumCols(); ++mat_col) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
        }
    }
}

#include <immintrin.h>

inline __m256i mul_int8(__m256i a, __m256i b) {
    // avx2 can only multiply 16/32 bit integers

    // sign extend to 16 bit
    __m256i a_low = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a));
    __m256i a_high = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1));

    __m256i b_low = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
    __m256i b_high = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));

    // multiply
    __m256i ab_low = _mm256_mullo_epi16(a_low, b_low);
    __m256i ab_high = _mm256_mullo_epi16(a_high, b_high);

    // pack to int8 (a,b,a,b,...)
    __m256i packed = _mm256_packs_epi16(ab_low, ab_high);

    // we need to shuffle to get (a,a,...,b,b,...)
    return _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 2, 1, 0));
}

// avx2 -> 256 bits, int8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                    const DenseMatrix<int8_t> *vec) {

    const int8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *vec_values = vec->getValues();

    int8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int8_t vv = vec_values[mat_row];
        // simd part

        // load vec value and broadcast to entire vec
        __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 32); mat_col += 32) {
            // res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;

            // load mat values
            __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            // Multiply 32 * int8_t -> multiply
            __m256i prod_v = mul_int8(vec_v, mat_v);

            // accumulate the result

            // load res values
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumluate res values
            __m256i res_v_accumulated = _mm256_add_epi8(res_v, prod_v);
            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 32)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

// avx2 -> 256 bits, int32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                    const DenseMatrix<int32_t> *vec) {

    const int32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *vec_values = vec->getValues();

    int32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // load vec value and broadcast to entire vec
        __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 8); mat_col += 8) {
            // res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;

            // load mat values
            __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            // FMA instruction only operate on doubles/ floats
            __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);

            // accumulate the result

            // load res values
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumluate res values
            __m256i res_v_accumulated = _mm256_add_epi32(res_v, prod_v);
            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 8)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// multiply for avx2 for int64
inline __m256i mul_int64(__m256i a, __m256i b) {
    // avx2 can only multiply 16/32 bit integers

    // mask to extract lower 32 bits
    const __m256i mask_low = _mm256_set1_epi64x(0xFFFFFFFFLL);

    // extract lower 32 bits
    __m256i a_low = _mm256_and_si256(a, mask_low);
    __m256i b_low = _mm256_and_si256(b, mask_low);

    // extract upper 32 bits
    __m256i a_high = _mm256_srli_epi64(a, 32);
    __m256i b_high = _mm256_srli_epi64(b, 32);

    // multiply all parts (a_high x b_high is discarded as it would overflow most likely)
    __m256i ab_low = _mm256_mullo_epi32(a_low, b_low);
    __m256i a_low_b_high = _mm256_mullo_epi32(a_low, b_high);
    __m256i a_high_b_low = _mm256_mullo_epi32(a_high, b_low);

    // shift
    __m256i a_low_b_high_shift = _mm256_slli_epi64(a_low_b_high, 32);
    __m256i a_high_b_low_shift = _mm256_slli_epi64(a_high_b_low, 32);

    // add (mod 2^64, natural wrap‑around)
    __m256i sum01 = _mm256_add_epi64(ab_low, a_low_b_high_shift);
    return _mm256_add_epi64(sum01, a_high_b_low_shift);
}

// avx2 -> 256 bits, int64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *mat,
                                    const DenseMatrix<int64_t> *vec) {

    const int64_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int64_t *vec_values = vec->getValues();

    int64_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 4);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 4) {
            __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            __m256i prod_v = mul_int64(vec_v, mat_v);
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            __m256i res_v_accumulated = _mm256_add_epi64(res_v, prod_v);
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, float * 8 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<float> *&res, const DenseMatrix<float> *mat,
                                    const DenseMatrix<float> *vec) {

    const float *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const float *vec_values = vec->getValues();

    float *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const float vv = vec_values[mat_row];
        // simd part

        // load vec value and broadcast to entire vec
        __m256 vec_v = _mm256_set1_ps(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 8); mat_col += 8) {
            // res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;

            // load mat values
            __m256 mat_v = _mm256_loadu_ps((const float *)&mat_values[mat_row * mat_skip + mat_col]);

            // load res values
            __m256 res_v = _mm256_loadu_ps((const float *)&res_values[mat_col]);

            // Multiply mat values with vec values and add to result (with FMA extension)
            __m256 fma_v = _mm256_fmadd_ps(vec_v, mat_v, res_v);

            // store res values
            _mm256_storeu_ps(&res_values[mat_col], fma_v);
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 8)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}

// avx2 -> 256 bits, double * 4 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<double> *&res, const DenseMatrix<double> *mat,
                                    const DenseMatrix<double> *vec) {

    const double *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const double *vec_values = vec->getValues();

    double *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const double vv = vec_values[mat_row];
        // simd part

        // load vec value and broadcast to entire vec
        __m256d vec_v = _mm256_set1_pd(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < num_cols && mat_col < num_cols - (num_cols % 4); mat_col += 4) {
            // res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;

            // load mat values
            __m256d mat_v = _mm256_loadu_pd((const double *)&mat_values[mat_row * mat_skip + mat_col]);

            // load res values
            __m256d res_v = _mm256_loadu_pd((const double *)&res_values[mat_col]);

            // Multiply mat values with vec values and add to result (with FMA extension)
            __m256d fma_v = _mm256_fmadd_pd(vec_v, mat_v, res_v);

            // store res values
            _mm256_storeu_pd(&res_values[mat_col], fma_v);
        }

        // Tail
        for (size_t mat_col_remaining{num_cols - (num_cols % 4)}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
template <class VT>
