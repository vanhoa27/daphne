#pragma once

#include <immintrin.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "helper.hpp"

// IDEA(gemv optimized 5): use intrinsics
// NOTE: uint behave almost the same as the signed versions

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
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = mul_int8(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumulate res values
            const __m256i res_v_accumulated = _mm256_add_epi8(res_v, prod_v);

            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, uint8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                                    const DenseMatrix<uint8_t> *vec) {

    const uint8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint8_t *vec_values = vec->getValues();

    uint8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = mul_int8(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumulate res values
            const __m256i res_v_accumulated = _mm256_add_epi8(res_v, prod_v);

            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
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
    const size_t mat_col_vec_max = num_cols - (num_cols % 8);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 8) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumluate res values
            const __m256i res_v_accumulated = _mm256_add_epi32(res_v, prod_v);

            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, uint32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                                    const DenseMatrix<uint32_t> *vec) {

    const uint32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint32_t *vec_values = vec->getValues();

    uint32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 8);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 8) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumluate res values
            const __m256i res_v_accumulated = _mm256_add_epi32(res_v, prod_v);

            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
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
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 4) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = mul_int64(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumluate res values
            const __m256i res_v_accumulated = _mm256_add_epi64(res_v, prod_v);

            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, uint64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized5(DenseMatrix<uint64_t> *&res, const DenseMatrix<uint64_t> *mat,
                                    const DenseMatrix<uint64_t> *vec) {

    const uint64_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint64_t *vec_values = vec->getValues();

    uint64_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 4);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 4) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = mul_int64(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumluate res values
            const __m256i res_v_accumulated = _mm256_add_epi64(res_v, prod_v);

            // store res values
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
    const size_t mat_col_vec_max = num_cols - (num_cols % 8);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256 vec_v = _mm256_set1_ps(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 8) {
            // load mat values
            const __m256 mat_v = _mm256_loadu_ps((const float *)&mat_values[mat_row * mat_skip + mat_col]);

            // load res values
            const __m256 res_v = _mm256_loadu_ps((const float *)&res_values[mat_col]);

#if defined(__FMA__)
            // Multiply mat values with vec values and add to result (with FMA extension)
            const __m256 fma_v = _mm256_fmadd_ps(mat_v, vec_v, res_v);
#else
            // Multiply mat values with vec values and add to result (without FMA extension)
            const __m256 prod_v = _mm256_mul_ps(mat_v, vec_v);
            const __m256 fma_v = _mm256_add_ps(res_v, prod_v);
#endif

            // store res values
            _mm256_storeu_ps(&res_values[mat_col], fma_v);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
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
    const size_t mat_col_vec_max = num_cols - (num_cols % 4);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256d vec_v = _mm256_set1_pd(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 4) {
            // load mat values
            const __m256d mat_v = _mm256_loadu_pd((const double *)&mat_values[mat_row * mat_skip + mat_col]);

            // load res values
            const __m256d res_v = _mm256_loadu_pd((const double *)&res_values[mat_col]);

#if defined(__FMA__)
            // Multiply mat values with vec values and add to result (with FMA extension)
            const __m256d fma_v = _mm256_fmadd_pd(mat_v, vec_v, res_v);
#else
            // Multiply mat values with vec values and add to result (without FMA extension)
            const __m256d prod_v = _mm256_mul_pd(mat_v, vec_v);
            const __m256d fma_v = _mm256_add_pd(res_v, prod_v);
#endif

            // store res values
            _mm256_storeu_pd(&res_values[mat_col], fma_v);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}
