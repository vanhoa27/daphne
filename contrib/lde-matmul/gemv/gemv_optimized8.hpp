#pragma once

#include <cstdint>
#include <immintrin.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "helper.hpp"

// IDEA(gemv optimized 8): use intrinsics, intrinsics for tail, tile by 2

template <class VT>
inline void generic_gemv_optimized8(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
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

// NOTE: there is no maskedload/ store for `epi8` thus we cant use this technique here
// avx2 -> 256 bits, int8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                    const DenseMatrix<int8_t> *vec) {

    const int8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *vec_values = vec->getValues();

    int8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);
    const size_t half = num_rows / 2; // this is truncated

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);
        const __m256i vec_v2 = _mm256_set1_epi8(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int8(vec_v, mat_v);
            res_v = _mm256_add_epi8(res_v, prod_v);

            const __m256i mat_v2 =
                _mm256_loadu_si256((const __m256i *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

            const __m256i prod_v2 = mul_int8(vec_v2, mat_v2);
            res_v = _mm256_add_epi8(res_v, prod_v2);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
            res_values[mat_col_remaining] +=
                mat_values[(mat_row + half) * mat_skip + mat_col_remaining] * vec_values[mat_row + half];
        }
    }

    // tail if we have odd number of rows
    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int8(vec_v, mat_v);
            res_v = _mm256_add_epi8(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// NOTE: there is no maskedload/ store for `epi8` thus we cant use this technique here
// avx2 -> 256 bits, uint8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                                    const DenseMatrix<uint8_t> *vec) {

    const uint8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint8_t *vec_values = vec->getValues();

    uint8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);
    const size_t half = num_rows / 2; // this is truncated

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);
        const __m256i vec_v2 = _mm256_set1_epi8(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i prod_v = mul_int8(vec_v, mat_v);
            res_v = _mm256_add_epi8(res_v, prod_v);

            const __m256i mat_v2 =
                _mm256_loadu_si256((const __m256i *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

            const __m256i prod_v2 = mul_int8(vec_v2, mat_v2);
            res_v = _mm256_add_epi8(res_v, prod_v2);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
            res_values[mat_col_remaining] +=
                mat_values[(mat_row + half) * mat_skip + mat_col_remaining] * vec_values[mat_row + half];
        }
    }

    // tail if we have odd number of rows
    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int8(vec_v, mat_v);
            const __m256i res_v_acc = _mm256_add_epi8(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_acc);
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, int32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                    const DenseMatrix<int32_t> *vec) {

    const int32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *vec_values = vec->getValues();

    int32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    size_t max_cols = num_cols - (num_cols % 8);

    if (max_cols == 0) {
        max_cols -= 8;
    }

    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);

    const size_t half = num_rows / 2; // this is truncated

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);
        const __m256i vec_v2 = _mm256_set1_epi32(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
            res_v = _mm256_add_epi32(res_v, prod_v);

            const __m256i mat_v2 =
                _mm256_loadu_si256((const __m256i *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

            const __m256i prod_v2 = _mm256_mullo_epi32(vec_v2, mat_v2);
            res_v = _mm256_add_epi32(res_v, prod_v2);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        __m256i res_v = _mm256_maskload_epi32(&res_values[max_cols], mask);
        const __m256i mat_v = _mm256_maskload_epi32(&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        res_v = _mm256_add_epi32(res_v, prod_v);

        const __m256i mat_v2 = _mm256_maskload_epi32(&mat_values[(mat_row + half) * mat_skip + max_cols], mask);
        const __m256i prod_v2 = _mm256_mullo_epi32(vec_v2, mat_v2);
        res_v = _mm256_add_epi32(res_v, prod_v2);

        _mm256_maskstore_epi32(&res_values[max_cols], mask, res_v);
    }

    // tail if we have odd number of rows
    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], _mm256_add_epi32(res_v, prod_v));
        }

        __m256i res_v = _mm256_maskload_epi32(&res_values[max_cols], mask);
        const __m256i mat_v = _mm256_maskload_epi32(&mat_values[mat_row * mat_skip + max_cols], mask);
        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        res_v = _mm256_add_epi32(res_v, prod_v);
        _mm256_maskstore_epi32(&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, uint32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                                    const DenseMatrix<uint32_t> *vec) {

    const uint32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint32_t *vec_values = vec->getValues();

    uint32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    size_t max_cols = num_cols - (num_cols % 8);

    if (max_cols == 0) {
        max_cols -= 8;
    }

    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);

    const size_t half = num_rows / 2; // this is truncated

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);
        const __m256i vec_v2 = _mm256_set1_epi32(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
            res_v = _mm256_add_epi32(res_v, prod_v);

            const __m256i mat_v2 =
                _mm256_loadu_si256((const __m256i *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

            const __m256i prod_v2 = _mm256_mullo_epi32(vec_v2, mat_v2);
            res_v = _mm256_add_epi32(res_v, prod_v2);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        __m256i res_v = _mm256_maskload_epi32((const int *)&res_values[max_cols], mask);
        const __m256i mat_v = _mm256_maskload_epi32((const int *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        res_v = _mm256_add_epi32(res_v, prod_v);

        const __m256i mat_v2 =
            _mm256_maskload_epi32((const int *)&mat_values[(mat_row + half) * mat_skip + max_cols], mask);
        const __m256i prod_v2 = _mm256_mullo_epi32(vec_v2, mat_v2);
        res_v = _mm256_add_epi32(res_v, prod_v2);

        _mm256_maskstore_epi32((int *)&res_values[max_cols], mask, res_v);
    }

    // tail if we have odd number of rows
    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], _mm256_add_epi32(res_v, prod_v));
        }

        __m256i res_v = _mm256_maskload_epi32((const int *)&res_values[max_cols], mask);
        const __m256i mat_v = _mm256_maskload_epi32((const int *)&mat_values[mat_row * mat_skip + max_cols], mask);
        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        res_v = _mm256_add_epi32(res_v, prod_v);
        _mm256_maskstore_epi32((int *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, int64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *mat,
                                    const DenseMatrix<int64_t> *vec) {

    const int64_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int64_t *vec_values = vec->getValues();

    int64_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t half = num_rows / 2; // this is truncated
    size_t max_cols = num_cols - (num_cols % 4);

    if (max_cols == 0) {
        max_cols -= 4;
    }

    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);
        const __m256i vec_v2 = _mm256_set1_epi64x(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int64(vec_v, mat_v);
            res_v = _mm256_add_epi64(res_v, prod_v);

            const __m256i mat_v2 =
                _mm256_loadu_si256((const __m256i *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

            const __m256i prod_v2 = mul_int64(vec_v2, mat_v2);
            res_v = _mm256_add_epi64(res_v, prod_v2);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm256_add_epi64(res_v, prod_v);

        const __m256i mat_v2 =
            _mm256_maskload_epi64((const long long *)&mat_values[(mat_row + half) * mat_skip + max_cols], mask);
        const __m256i prod_v2 = mul_int64(vec_v2, mat_v2);
        res_v = _mm256_add_epi64(res_v, prod_v2);

        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }

    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int64(vec_v, mat_v);
            res_v = _mm256_add_epi64(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm256_add_epi64(res_v, prod_v);

        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, uint64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<uint64_t> *&res, const DenseMatrix<uint64_t> *mat,
                                    const DenseMatrix<uint64_t> *vec) {

    const uint64_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint64_t *vec_values = vec->getValues();

    uint64_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t half = num_rows / 2; // this is truncated
    size_t max_cols = num_cols - (num_cols % 4);

    if (max_cols == 0) {
        max_cols -= 4;
    }

    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);
        const __m256i vec_v2 = _mm256_set1_epi64x(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int64(vec_v, mat_v);
            res_v = _mm256_add_epi64(res_v, prod_v);

            const __m256i mat_v2 =
                _mm256_loadu_si256((const __m256i *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

            const __m256i prod_v2 = mul_int64(vec_v2, mat_v2);
            res_v = _mm256_add_epi64(res_v, prod_v2);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm256_add_epi64(res_v, prod_v);

        const __m256i mat_v2 =
            _mm256_maskload_epi64((const long long *)&mat_values[(mat_row + half) * mat_skip + max_cols], mask);
        const __m256i prod_v2 = mul_int64(vec_v2, mat_v2);
        res_v = _mm256_add_epi64(res_v, prod_v2);

        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }

    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int64(vec_v, mat_v);
            res_v = _mm256_add_epi64(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
        }

        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm256_add_epi64(res_v, prod_v);

        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, float * 8 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<float> *&res, const DenseMatrix<float> *mat,
                                    const DenseMatrix<float> *vec) {

    const float *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const float *vec_values = vec->getValues();

    float *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t half = num_rows / 2; // this is truncated
    size_t max_cols = num_cols - (num_cols % 8);

    if (max_cols == 0) {
        max_cols -= 8;
    }

    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256 vec_v = _mm256_set1_ps(vec_values[mat_row]);
        const __m256 vec_v2 = _mm256_set1_ps(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            __m256 res_v = _mm256_loadu_ps((const float *)&res_values[mat_col]);
            const __m256 mat_v = _mm256_loadu_ps((const float *)&mat_values[mat_row * mat_skip + mat_col]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_ps(mat_v, vec_v, res_v);
#else
            const __m256 prod_v = _mm256_mul_ps(mat_v, vec_v);
            res_v = _mm256_add_ps(res_v, prod_v);
#endif

            const __m256 mat_v2 = _mm256_loadu_ps((const float *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_ps(mat_v2, vec_v2, res_v);
#else
            const __m256 prod_v2 = _mm256_mul_ps(mat_v2, vec_v2);
            res_v = _mm256_add_ps(res_v, prod_v2);
#endif

            _mm256_storeu_ps(&res_values[mat_col], res_v);
        }

        __m256 res_v = _mm256_maskload_ps((const float *)&res_values[max_cols], mask);
        const __m256 mat_v = _mm256_maskload_ps((const float *)&mat_values[mat_row * mat_skip + max_cols], mask);

#if defined(__FMA__)
        res_v = _mm256_fmadd_ps(mat_v, vec_v, res_v);
#else
        const __m256 prod_v = _mm256_mul_ps(mat_v, vec_v);
        res_v = _mm256_add_ps(res_v, prod_v);
#endif

        const __m256 mat_v2 =
            _mm256_maskload_ps((const float *)&mat_values[(mat_row + half) * mat_skip + max_cols], mask);

#if defined(__FMA__)
        res_v = _mm256_fmadd_ps(mat_v2, vec_v2, res_v);
#else
        const __m256 prod_v2 = _mm256_mul_ps(mat_v2, vec_v2);
        res_v = _mm256_add_ps(res_v, prod_v2);
#endif

        _mm256_maskstore_ps((float *)&res_values[max_cols], mask, res_v);
    }

    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256 vec_v = _mm256_set1_ps(vec_values[mat_row]);
        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            __m256 res_v = _mm256_loadu_ps((const float *)&res_values[mat_col]);
            const __m256 mat_v = _mm256_loadu_ps((const float *)&mat_values[mat_row * mat_skip + mat_col]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_ps(mat_v, vec_v, res_v);
#else
            const __m256 prod_v = _mm256_mul_ps(mat_v, vec_v);
            res_v = _mm256_add_ps(res_v, prod_v);
#endif

            _mm256_storeu_ps(&res_values[mat_col], res_v);
        }

        __m256 res_v = _mm256_maskload_ps((const float *)&res_values[max_cols], mask);
        const __m256 mat_v = _mm256_maskload_ps((const float *)&mat_values[mat_row * mat_skip + max_cols], mask);

#if defined(__FMA__)
        res_v = _mm256_fmadd_ps(mat_v, vec_v, res_v);
#else
        const __m256 prod_v = _mm256_mul_ps(mat_v, vec_v);
        res_v = _mm256_add_ps(res_v, prod_v);
#endif

        _mm256_maskstore_ps((float *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, double * 4 = 256 bits
template <>
inline void generic_gemv_optimized8(DenseMatrix<double> *&res, const DenseMatrix<double> *mat,
                                    const DenseMatrix<double> *vec) {

    const double *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const double *vec_values = vec->getValues();

    double *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t half = num_rows / 2; // this is truncated

    size_t max_cols = num_cols - (num_cols % 4);

    if (max_cols == 0) {
        max_cols -= 4;
    }

    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);

    for (size_t mat_row{0}; mat_row < half; ++mat_row) {
        const __m256d vec_v = _mm256_set1_pd(vec_values[mat_row]);
        const __m256d vec_v2 = _mm256_set1_pd(vec_values[mat_row + half]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            __m256d res_v = _mm256_loadu_pd((const double *)&res_values[mat_col]);
            const __m256d mat_v = _mm256_loadu_pd((const double *)&mat_values[mat_row * mat_skip + mat_col]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_pd(mat_v, vec_v, res_v);
#else
            const __m256d prod_v = _mm256_mul_pd(mat_v, vec_v);
            res_v = _mm256_add_pd(res_v, prod_v);
#endif

            const __m256d mat_v2 = _mm256_loadu_pd((const double *)&mat_values[(mat_row + half) * mat_skip + mat_col]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_pd(mat_v2, vec_v2, res_v);
#else
            const __m256d prod_v2 = _mm256_mul_pd(mat_v2, vec_v2);
            res_v = _mm256_add_pd(res_v, prod_v2);
#endif

            _mm256_storeu_pd(&res_values[mat_col], res_v);
        }

        __m256d res_v = _mm256_maskload_pd((const double *)&res_values[max_cols], mask);
        const __m256d mat_v = _mm256_maskload_pd((const double *)&mat_values[mat_row * mat_skip + max_cols], mask);

#if defined(__FMA__)
        res_v = _mm256_fmadd_pd(mat_v, vec_v, res_v);
#else
        const __m256d prod_v = _mm256_mul_pd(mat_v, vec_v);
        res_v = _mm256_add_pd(res_v, prod_v);
#endif

        const __m256d mat_v2 =
            _mm256_maskload_pd((const double *)&mat_values[(mat_row + half) * mat_skip + max_cols], mask);

#if defined(__FMA__)
        res_v = _mm256_fmadd_pd(mat_v2, vec_v2, res_v);
#else
        const __m256d prod_v2 = _mm256_mul_pd(mat_v2, vec_v2);
        res_v = _mm256_add_pd(res_v, prod_v2);
#endif

        _mm256_maskstore_pd((double *)&res_values[max_cols], mask, res_v);
    }

    // tail if we have odd number of rows
    if (num_rows % 2 != 0) {
        const size_t mat_row{num_rows - 1};
        const __m256d vec_v = _mm256_set1_pd(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            __m256d res_v = _mm256_loadu_pd((const double *)&res_values[mat_col]);
            const __m256d mat_v = _mm256_loadu_pd((const double *)&mat_values[mat_row * mat_skip + mat_col]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_pd(mat_v, vec_v, res_v);
#else
            const __m256d prod_v = _mm256_mul_pd(mat_v, vec_v);
            res_v = _mm256_add_pd(res_v, prod_v);
#endif

            _mm256_storeu_pd((double *)&res_values[mat_col], res_v);
        }

        __m256d res_v = _mm256_maskload_pd((const double *)&res_values[max_cols], mask);
        const __m256d mat_v = _mm256_maskload_pd((const double *)&mat_values[mat_row * mat_skip + max_cols], mask);

#if defined(__FMA__)
        res_v = _mm256_fmadd_pd(mat_v, vec_v, res_v);
#else
        const __m256d prod_v = _mm256_mul_pd(mat_v, vec_v);
        res_v = _mm256_add_pd(res_v, prod_v);
#endif

        _mm256_maskstore_pd((double *)&res_values[max_cols], mask, res_v);
    }
}
