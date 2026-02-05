#pragma once

#include <cstdint>
#include <immintrin.h>
#include <omp.h>

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include "helper.hpp"

// IDEA(gemv optimized 14): use intrinsics, intrinsics for tail, openMP, openMP's reduction

template <class VT>
inline void generic_gemv_optimized14(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *__restrict__ vec_values = vec->getValues();

    VT *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    const size_t mat_col_vec_max = num_cols - (num_cols % 4);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];
        for (size_t mat_col = 0; mat_col < mat_col_vec_max; mat_col += 4) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
        }

        // Tail
        for (size_t mat_col_remaining = mat_col_vec_max; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
// NOTE: there is no maskedload/ store for `epi8` thus we cant use this technique here
// avx2 -> 256 bits, int8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                     const DenseMatrix<int8_t> *vec) {

    const int8_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *__restrict__ vec_values = vec->getValues();

    int8_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col = 0; mat_col < mat_col_vec_max; mat_col += 32) {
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
        for (size_t mat_col_remaining = mat_col_vec_max; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// NOTE: there is no maskedload/ store for `epi8` thus we cant use this technique here
// avx2 -> 256 bits, uint8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                                     const DenseMatrix<uint8_t> *vec) {

    const uint8_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint8_t *__restrict__ vec_values = vec->getValues();
    uint8_t *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col = 0; mat_col < mat_col_vec_max; mat_col += 32) {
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
        for (size_t mat_col_remaining = mat_col_vec_max; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, int32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                     const DenseMatrix<int32_t> *vec) {

    const int32_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *__restrict__ vec_values = vec->getValues();
    int32_t *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    size_t max_cols = num_cols - (num_cols % 8);

    // we always want to operate on at least 1 element as the tail
    if (max_cols == 0) {
        max_cols -= 8;
    }

    // set up the array to load mask from
    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    // load the mask with offset of #elements in ymm register - #elements in tail
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);
    // this mask can be used in every iteration as we have static dimensions of the matrix, thus this approach is
    // preferred over creating the mask every time with a compare

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

#pragma GCC unroll 4
        for (size_t mat_col = 0; mat_col < max_cols; mat_col += 8) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i res_v_accumulated = _mm256_add_epi32(res_v, prod_v);
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256i res_v = _mm256_maskload_epi32(&res_values[max_cols], mask);
        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        const __m256i mat_v = _mm256_maskload_epi32(&mat_values[mat_row * mat_skip + max_cols], mask);
        // Multiply
        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        // ADD
        res_v = _mm256_add_epi32(res_v, prod_v);
        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi32(&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, uint32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                                     const DenseMatrix<uint32_t> *vec) {

    const uint32_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint32_t *__restrict__ vec_values = vec->getValues();
    uint32_t *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    size_t max_cols = num_cols - (num_cols % 8);

    // we always want to operate on at least 1 element as the tail
    if (max_cols == 0) {
        max_cols -= 8;
    }

    // set up the array to load mask from
    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    // load the mask with offset of #elements in ymm register - #elements in tail
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);
    // this mask can be used in every iteration as we have static dimensions of the matrix, thus this approach is
    // preferred over creating the mask every time with a compare

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i res_v_accumulated = _mm256_add_epi32(res_v, prod_v);
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256i res_v = _mm256_maskload_epi32((const int32_t *)&res_values[max_cols], mask);
        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        const __m256i mat_v = _mm256_maskload_epi32((const int32_t *)&mat_values[mat_row * mat_skip + max_cols], mask);
        // Multiply
        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        // ADD
        res_v = _mm256_add_epi32(res_v, prod_v);
        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi32((int32_t *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, int64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *mat,
                                     const DenseMatrix<int64_t> *vec) {

    const int64_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int64_t *__restrict__ vec_values = vec->getValues();
    int64_t *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    size_t max_cols = num_cols - (num_cols % 4);

    // we always want to operate on at least 1 element as the tail
    if (max_cols == 0) {
        max_cols -= 4;
    }

    // set up the array to load mask from
    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    // load the mask with offset of #elements in ymm register - #elements in tail
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);
    // this mask can be used in every iteration as we have static dimensions of the matrix, thus this approach is
    // preferred over creating the mask every time with a compare

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = mul_int64(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumulate res values
            const __m256i res_v_accumulated = _mm256_add_epi64(res_v, prod_v);

            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);
        // Multiply
        const __m256i prod_v = mul_int64(vec_v, mat_v);
        // ADD
        res_v = _mm256_add_epi64(res_v, prod_v);
        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, uint64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<uint64_t> *&res, const DenseMatrix<uint64_t> *mat,
                                     const DenseMatrix<uint64_t> *vec) {

    const uint64_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint64_t *__restrict__ vec_values = vec->getValues();
    uint64_t *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    size_t max_cols = num_cols - (num_cols % 4);

    // we always want to operate on at least 1 element as the tail
    if (max_cols == 0) {
        max_cols -= 4;
    }

    // set up the array to load mask from
    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    // load the mask with offset of #elements in ymm register - #elements in tail
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);
    // this mask can be used in every iteration as we have static dimensions of the matrix, thus this approach is
    // preferred over creating the mask every time with a compare

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            // load mat values
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            // Multiply mat values with vec values
            const __m256i prod_v = mul_int64(vec_v, mat_v);

            // load res values
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            // accumulate res values
            const __m256i res_v_accumulated = _mm256_add_epi64(res_v, prod_v);

            // store res values
            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);
        // Multiply
        const __m256i prod_v = mul_int64(vec_v, mat_v);
        // ADD
        res_v = _mm256_add_epi64(res_v, prod_v);
        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, float * 8 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<float> *&res, const DenseMatrix<float> *mat,
                                     const DenseMatrix<float> *vec) {

    const float *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const float *__restrict__ vec_values = vec->getValues();
    float *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    size_t max_cols = num_cols - (num_cols % 8);

    // we always want to operate on at least 1 element as the tail
    if (max_cols == 0) {
        max_cols -= 8;
    }

    // set up the array to load mask from
    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    // load the mask with offset of #elements in ymm register - #elements in tail
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);
    // this mask can be used in every iteration as we have static dimensions of the matrix, thus this approach is
    // preferred over creating the mask every time with a compare

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256 vec_v = _mm256_set1_ps(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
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

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256 res_v = _mm256_maskload_ps((const float *)&res_values[max_cols], mask);
        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        const __m256 mat_v = _mm256_maskload_ps((const float *)&mat_values[mat_row * mat_skip + max_cols], mask);

#if defined(__FMA__)
        // Multiply mat values with vec values and add to result (with FMA extension)
        const __m256 fma_v = _mm256_fmadd_ps(mat_v, vec_v, res_v);
#else
        // Multiply mat values with vec values and add to result (without FMA extension)
        const __m256 prod_v = _mm256_mul_ps(mat_v, vec_v);
        const __m256 fma_v = _mm256_add_ps(res_v, prod_v);
#endif

        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_ps(&res_values[max_cols], mask, fma_v);
    }
}

// avx2 -> 256 bits, double * 4 = 256 bits
template <>
inline void generic_gemv_optimized14(DenseMatrix<double> *&res, const DenseMatrix<double> *mat,
                                     const DenseMatrix<double> *vec) {

    const double *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const double *__restrict__ vec_values = vec->getValues();
    double *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    size_t max_cols = num_cols - (num_cols % 4);

    // we always want to operate on at least 1 element as the tail
    if (max_cols == 0) {
        max_cols -= 4;
    }

    // set up the array to load mask from
    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    // load the mask with offset of #elements in ymm register - #elements in tail
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);
    // this mask can be used in every iteration as we have static dimensions of the matrix, thus this approach is
    // preferred over creating the mask every time with a compare

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        // broadcast value to entire vec
        const __m256d vec_v = _mm256_set1_pd(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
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

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256d res_v = _mm256_maskload_pd((const double *)&res_values[max_cols], mask);
        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        const __m256d mat_v = _mm256_maskload_pd((const double *)&mat_values[mat_row * mat_skip + max_cols], mask);

#if defined(__FMA__)
        // Multiply mat values with vec values and add to result (with FMA extension)
        const __m256d fma_v = _mm256_fmadd_pd(mat_v, vec_v, res_v);
#else
        // Multiply mat values with vec values and add to result (without FMA extension)
        const __m256d prod_v = _mm256_mul_pd(mat_v, vec_v);
        const __m256d fma_v = _mm256_add_pd(res_v, prod_v);
#endif

        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_pd(&res_values[max_cols], mask, fma_v);
    }
}
