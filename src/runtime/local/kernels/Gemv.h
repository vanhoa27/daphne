/*
 * Copyright 2021 The DAPHNE Consortium
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SRC_RUNTIME_LOCAL_KERNELS_GEMV_H
#define SRC_RUNTIME_LOCAL_KERNELS_GEMV_H

#include <immintrin.h>
#include <omp.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <runtime/local/kernels/simd_multiply.h>

#include <cblas.h>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTRes, class DTMat, class DTVec> struct Gemv {
    static void apply(DTRes *&res, const DTMat *mat, const DTVec *vec, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <class DTRes, class DTMat, class DTVec> void gemv(DTRes *&res, const DTMat *mat, const DTVec *vec, DCTX(ctx)) {
    Gemv<DTRes, DTMat, DTVec>::apply(res, mat, vec, ctx);
}

// ****************************************************************************
// (Partial) template specializations for different data/value types
// ****************************************************************************

// ----------------------------------------------------------------------------
// DenseMatrix <- DenseMatrix @ DenseMatrix (vector)
// ----------------------------------------------------------------------------

template <> struct Gemv<DenseMatrix<double>, DenseMatrix<double>, DenseMatrix<double>> {
    static void apply(DenseMatrix<double> *&res, const DenseMatrix<double> *mat, const DenseMatrix<double> *vec,
                      DCTX(ctx)) {
        const size_t numRows = mat->getNumRows();
        const size_t numCols = mat->getNumCols();

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<double>>(numCols, 1, false);

        cblas_dgemv(CblasRowMajor, CblasTrans, numRows, numCols, 1.0, mat->getValues(), mat->getRowSkip(),
                    vec->getValues(), vec->getRowSkip(), 0.0, res->getValues(), res->getRowSkip());
    }
};

template <> struct Gemv<DenseMatrix<float>, DenseMatrix<float>, DenseMatrix<float>> {
    static void apply(DenseMatrix<float> *&res, const DenseMatrix<float> *mat, const DenseMatrix<float> *vec,
                      DCTX(ctx)) {
        const size_t numRows = mat->getNumRows();
        const size_t numCols = mat->getNumCols();

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<float>>(numCols, 1, false);

        cblas_sgemv(CblasRowMajor, CblasTrans, numRows, numCols, 1.0, mat->getValues(), mat->getRowSkip(),
                    vec->getValues(), vec->getRowSkip(), 0.0, res->getValues(), res->getRowSkip());
    }
};

template <typename VT> struct Gemv<DenseMatrix<VT>, DenseMatrix<VT>, DenseMatrix<VT>> {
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
            res = DataObjectFactory::create<DenseMatrix<VT>>(lhs_nr_col, 1, false);

        ctx->logger->info("gemv_optimized(A[{},{}], x[{},{}])", lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col);

        gemv_multithreaded(res, lhs, rhs);
    }
};

template <class VT>
inline void gemv_multithreaded(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    memset(res_values, VT(0), sizeof(VT) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];
#pragma omp simd
        for (size_t mat_col = 0; mat_col < num_cols; ++mat_col) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
        }
    }
}

// Do we have the avx512 extensions needed?
#if defined(__AVX512F__) && defined(__AVX512BW__)
// avx512 -> 512 bits, int8_t * 64 = 512 bits
template <>
inline void gemv_multithreaded(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                               const DenseMatrix<int8_t> *vec) {
    const int8_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const int8_t *__restrict__ vec_values = vec->getValues();
    int8_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 64;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 64 : num_cols - cols_rem;

    // Set up the mask for tail handling, as the column do not change, we can compute the mask once
    const __mmask64 mask = cols_rem == 0 ? 0xFFFFFFFFFFFFFFFFull : (__mmask64)(1ull << cols_rem) - 1;

    memset(res_values, 0, sizeof(int8_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m512i vec_v = _mm512_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col = 0; mat_col < max_cols; mat_col += 64) {
            const __m512i res_v = _mm512_loadu_epi8(&res_values[mat_col]);
            const __m512i mat_v = _mm512_loadu_epi8(&mat_values[mat_row * mat_skip + mat_col]);

            const __m512i prod_v = mul_int8(vec_v, mat_v);
            const __m512i res_v_accumulated = _mm512_add_epi8(res_v, prod_v);

            _mm512_storeu_epi8(&res_values[mat_col], res_v_accumulated);
        }

        // Tail (we do a masked load/ store as we might have not a full 64 items in the column left)
        __m512i res_v = _mm512_maskz_loadu_epi8(mask, &res_values[max_cols]);
        const __m512i mat_v = _mm512_maskz_loadu_epi8(mask, &mat_values[mat_row * mat_skip + max_cols]);

        const __m512i prod_v = mul_int8(vec_v, mat_v);
        const __m512i res_v_accumulated = _mm512_add_epi8(res_v, prod_v);

        _mm512_mask_storeu_epi8((__m512i *)&res_values[max_cols], mask, res_v_accumulated);
    }
}

// avx512 -> 512 bits, uint8_t * 64 = 512 bits
template <>
inline void gemv_multithreaded(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                               const DenseMatrix<uint8_t> *vec) {

    const uint8_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const uint8_t *__restrict__ vec_values = vec->getValues();
    uint8_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 64;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 64 : num_cols - cols_rem;

    // Set up the mask for tail handling, as the column do not change, we can compute the mask once
    const __mmask64 mask = cols_rem == 0 ? 0xFFFFFFFFFFFFFFFFull : (__mmask64)(1ull << cols_rem) - 1;

    memset(res_values, 0, sizeof(uint8_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m512i vec_v = _mm512_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col = 0; mat_col < max_cols; mat_col += 64) {
            const __m512i res_v = _mm512_loadu_epi8(&res_values[mat_col]);
            const __m512i mat_v = _mm512_loadu_epi8(&mat_values[mat_row * mat_skip + mat_col]);

            const __m512i prod_v = mul_int8(vec_v, mat_v);
            const __m512i res_v_accumulated = _mm512_add_epi8(res_v, prod_v);

            _mm512_storeu_epi8(&res_values[mat_col], res_v_accumulated);
        }

        // Tail (we do a masked load/ store as we might have not a full 64 items in the column left)

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m512i res_v = _mm512_maskz_loadu_epi8(mask, &res_values[max_cols]);
        const __m512i mat_v = _mm512_maskz_loadu_epi8(mask, &mat_values[mat_row * mat_skip + max_cols]);

        const __m512i prod_v = mul_int8(vec_v, mat_v);
        const __m512i res_v_accumulated = _mm512_add_epi8(res_v, prod_v);

        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm512_mask_storeu_epi8((__m512i *)&res_values[max_cols], mask, res_v_accumulated);
    }
}
#endif

#if defined(__AVX2__)
// We dont have the required extensions, fall back to AVX2
// avx2 -> 256 bits, int8_t * 32 = 256 bits
template <>
inline void gemv_multithreaded(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                               const DenseMatrix<int8_t> *vec) {

    const int8_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const int8_t *__restrict__ vec_values = vec->getValues();
    int8_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Max iteration before we land in the tail
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

    memset(res_values, 0, sizeof(int8_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col = 0; mat_col < mat_col_vec_max; mat_col += 32) {
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int8(vec_v, mat_v);
            const __m256i res_v_accumulated = _mm256_add_epi8(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail (there is no masked load/ store for the type `epi8`, thus we handle it iteratively)
        for (size_t mat_col_remaining = mat_col_vec_max; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, uint8_t * 32 = 256 bits
template <>
inline void gemv_multithreaded(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                               const DenseMatrix<uint8_t> *vec) {

    const uint8_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const uint8_t *__restrict__ vec_values = vec->getValues();
    uint8_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Max iteration before we land in the tail
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

    memset(res_values, 0, sizeof(uint8_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);

        for (size_t mat_col = 0; mat_col < mat_col_vec_max; mat_col += 32) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

            const __m256i prod_v = mul_int8(vec_v, mat_v);
            const __m256i res_v_accumulated = _mm256_add_epi8(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail (there is no masked load/ store for the type `epi8`, thus we handle it iteratively)
        for (size_t mat_col_remaining = mat_col_vec_max; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vec_values[mat_row];
        }
    }
}
#endif

// Do we have the avx512 extensions needed?
#if defined(__AVX512F__)
// avx512 -> 512 bits, int32_t * 16 = 512 bits
template <>
inline void gemv_multithreaded(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                               const DenseMatrix<int32_t> *vec) {

    const int32_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const int32_t *__restrict__ vec_values = vec->getValues();
    int32_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 16;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 16 : num_cols - cols_rem;

    // Set up the mask for tail handling, as the column do not change, we can compute the mask once
    const __mmask16 mask = cols_rem == 0 ? 0xFFFFu : (__mmask16)(1u << cols_rem) - 1;

    memset(res_values, 0, sizeof(int32_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m512i vec_v = _mm512_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col = 0; mat_col < max_cols; mat_col += 16) {
            const __m512i res_v = _mm512_loadu_epi32(&res_values[mat_col]);
            const __m512i mat_v = _mm512_loadu_epi32(&mat_values[mat_row * mat_skip + mat_col]);

            const __m512i prod_v = _mm512_mullo_epi32(vec_v, mat_v);
            const __m512i res_v_accumulated = _mm512_add_epi32(res_v, prod_v);

            _mm512_storeu_epi32(&res_values[mat_col], res_v_accumulated);
        }

        // Tail (we do a masked load/ store as we might have not a full 64 items in the column left)
        __m512i res_v = _mm512_maskz_loadu_epi32(mask, &res_values[max_cols]);
        const __m512i mat_v = _mm512_maskz_loadu_epi32(mask, &mat_values[mat_row * mat_skip + max_cols]);

        const __m512i prod_v = _mm512_mullo_epi32(vec_v, mat_v);
        res_v = _mm512_add_epi32(res_v, prod_v);

        _mm512_mask_storeu_epi32(&res_values[max_cols], mask, res_v);
    }
}

// avx512 -> 512 bits, uint32_t * 16 = 512 bits
template <>
inline void gemv_multithreaded(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                               const DenseMatrix<uint32_t> *vec) {

    const uint32_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const uint32_t *__restrict__ vec_values = vec->getValues();
    uint32_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 16;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 16 : num_cols - cols_rem;

    // Set up the mask for tail handling, as the column do not change, we can compute the mask once
    const __mmask16 mask = cols_rem == 0 ? 0xFFFFu : (__mmask16)(1u << cols_rem) - 1;

    memset(res_values, 0, sizeof(uint32_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m512i vec_v = _mm512_set1_epi32(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 16) {
            const __m512i mat_v = _mm512_loadu_epi32(&mat_values[mat_row * mat_skip + mat_col]);
            const __m512i res_v = _mm512_loadu_epi32(&res_values[mat_col]);

            const __m512i prod_v = _mm512_mullo_epi32(vec_v, mat_v);
            const __m512i res_v_accumulated = _mm512_add_epi32(res_v, prod_v);

            _mm512_storeu_epi32(&res_values[mat_col], res_v_accumulated);
        }

        // Tail (we do a masked load/ store as we might have not a full 64 items in the column left)
        __m512i res_v = _mm512_maskz_loadu_epi32(mask, &res_values[max_cols]);
        const __m512i mat_v = _mm512_maskz_loadu_epi32(mask, &mat_values[mat_row * mat_skip + max_cols]);

        const __m512i prod_v = _mm512_mullo_epi32(vec_v, mat_v);
        res_v = _mm512_add_epi32(res_v, prod_v);

        _mm512_mask_storeu_epi32(&res_values[max_cols], mask, res_v);
    }
}

// avx512 -> 512 bits, int64_t * 8 = 512 bits
template <>
inline void gemv_multithreaded(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *mat,
                               const DenseMatrix<int64_t> *vec) {

    const int64_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const int64_t *__restrict__ vec_values = vec->getValues();
    int64_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 8;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 8 : num_cols - cols_rem;

    // Set up the mask for tail handling, as the column do not change, we can compute the mask once
    const __mmask8 mask = cols_rem == 0 ? 0xFFu : (1u << cols_rem) - 1;

    memset(res_values, 0, sizeof(int64_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m512i vec_v = _mm512_set1_epi64(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            const __m512i res_v = _mm512_loadu_epi64(&res_values[mat_col]);
            const __m512i mat_v = _mm512_loadu_epi64(&mat_values[mat_row * mat_skip + mat_col]);

            const __m512i prod_v = mul_int64(vec_v, mat_v);

            const __m512i res_v_accumulated = _mm512_add_epi64(res_v, prod_v);

            _mm512_storeu_epi64(&res_values[mat_col], res_v_accumulated);
        }

        // Tail (we do a masked load/ store as we might have not a full 64 items in the column left)
        __m512i res_v = _mm512_maskz_loadu_epi64(mask, &res_values[max_cols]);
        const __m512i mat_v = _mm512_maskz_loadu_epi64(mask, &mat_values[mat_row * mat_skip + max_cols]);

        const __m512i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm512_add_epi64(res_v, prod_v);

        _mm512_mask_storeu_epi64(&res_values[max_cols], mask, res_v);
    }
}

// avx512 -> 512 bits, uint64_t * 8 = 512 bits
template <>
inline void gemv_multithreaded(DenseMatrix<uint64_t> *&res, const DenseMatrix<uint64_t> *mat,
                               const DenseMatrix<uint64_t> *vec) {

    const uint64_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint64_t *__restrict__ vec_values = vec->getValues();
    uint64_t *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 8;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 8 : num_cols - cols_rem;

    // Set up the mask for tail handling, as the column do not change, we can compute the mask once
    const __mmask8 mask = cols_rem == 0 ? 0xFFu : (__mmask8)(1u << cols_rem) - 1;

    memset(res_values, 0, sizeof(uint64_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m512i vec_v = _mm512_set1_epi64(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 8) {
            const __m512i res_v = _mm512_loadu_epi64(&res_values[mat_col]);
            const __m512i mat_v = _mm512_loadu_epi64(&mat_values[mat_row * mat_skip + mat_col]);

            const __m512i prod_v = mul_int64(vec_v, mat_v);
            const __m512i res_v_accumulated = _mm512_add_epi64(res_v, prod_v);

            _mm512_storeu_epi64(&res_values[mat_col], res_v_accumulated);
        }

        // Tail (we do a masked load/ store as we might have not a full 64 items in the column left)
        __m512i res_v = _mm512_maskz_loadu_epi64(mask, &res_values[max_cols]);
        const __m512i mat_v = _mm512_maskz_loadu_epi64(mask, &mat_values[mat_row * mat_skip + max_cols]);

        const __m512i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm512_add_epi64(res_v, prod_v);

        _mm512_mask_storeu_epi64(&res_values[max_cols], mask, res_v);
    }
}
#endif

#if defined(__AVX2__)
// We dont have the required extensions, fall back to AVX2
// avx2 -> 256 bits, int32_t * 8 = 256 bits
template <>
inline void gemv_multithreaded(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                               const DenseMatrix<int32_t> *vec) {

    const int32_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const int32_t *__restrict__ vec_values = vec->getValues();
    int32_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 8;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 8 : num_cols - cols_rem;

    // Set up the array to load mask from
    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    // Load the mask with offset of #elements in ymm register - #elements in tail, as the matrix dimensions are static
    // we only need to load the mask once
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);

    memset(res_values, 0, sizeof(int32_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);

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
        const __m256i mat_v = _mm256_maskload_epi32(&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        res_v = _mm256_add_epi32(res_v, prod_v);

        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi32(&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, uint32_t * 8 = 256 bits
template <>
inline void gemv_multithreaded(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                               const DenseMatrix<uint32_t> *vec) {

    const uint32_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const uint32_t *__restrict__ vec_values = vec->getValues();
    uint32_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 8;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 8 : num_cols - cols_rem;

    // Set up the array to load mask from
    const int32_t mask_array[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    // Load the mask with offset of #elements in ymm register - #elements in tail, as the matrix dimensions are static
    // we only need to load the mask once
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[8 - (num_cols - max_cols)]);

    memset(res_values, 0, sizeof(uint32_t) * num_cols);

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
        const __m256i mat_v = _mm256_maskload_epi32((const int32_t *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = _mm256_mullo_epi32(vec_v, mat_v);
        res_v = _mm256_add_epi32(res_v, prod_v);

        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi32((int32_t *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, int64_t * 4 = 256 bits
template <>
inline void gemv_multithreaded(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *mat,
                               const DenseMatrix<int64_t> *vec) {

    const int64_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int64_t *__restrict__ vec_values = vec->getValues();
    int64_t *__restrict__ res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t cols_rem = num_cols % 4;

    // Do have a tail?
    const size_t max_cols = cols_rem == 0 ? num_cols - 4 : num_cols - cols_rem;

    // Set up the array to load mask from
    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    // Load the mask with offset of #elements in ymm register - #elements in tail, as the matrix dimensions are static
    // we only need to load the mask once
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);

    memset(res_values, 0, sizeof(int64_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int64(vec_v, mat_v);
            const __m256i res_v_accumulated = _mm256_add_epi64(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm256_add_epi64(res_v, prod_v);

        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }
}

// avx2 -> 256 bits, uint64_t * 4 = 256 bits
template <>
inline void gemv_multithreaded(DenseMatrix<uint64_t> *&res, const DenseMatrix<uint64_t> *mat,
                               const DenseMatrix<uint64_t> *vec) {

    const uint64_t *__restrict__ mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();
    const uint64_t *__restrict__ vec_values = vec->getValues();
    uint64_t *__restrict__ res_values = res->getValues();
    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    // Do have a tail?
    const size_t cols_rem = num_cols % 4;

    // If we have no remainder we should use a full iteration as the tail
    const size_t max_cols = cols_rem == 0 ? num_cols - 4 : num_cols - cols_rem;

    // Set up the array to load mask from
    const int64_t mask_array[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    // Load the mask with offset of #elements in ymm register - #elements in tail, as the matrix dimensions are static
    // we only need to load the mask once
    const __m256i mask = _mm256_loadu_si256((const __m256i *)&mask_array[4 - (num_cols - max_cols)]);

    memset(res_values, 0, sizeof(uint64_t) * num_cols);

#pragma omp parallel for schedule(static) reduction(+ : res_values[ : num_cols])
    for (size_t mat_row = 0; mat_row < num_rows; ++mat_row) {
        const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);

        for (size_t mat_col{0}; mat_col < max_cols; mat_col += 4) {
            const __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);

            const __m256i prod_v = mul_int64(vec_v, mat_v);
            const __m256i res_v_accumulated = _mm256_add_epi64(res_v, prod_v);

            _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v_accumulated);
        }

        // Tail

        // Load the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a fault)
        __m256i res_v = _mm256_maskload_epi64((const long long *)&res_values[max_cols], mask);
        const __m256i mat_v =
            _mm256_maskload_epi64((const long long *)&mat_values[mat_row * mat_skip + max_cols], mask);

        const __m256i prod_v = mul_int64(vec_v, mat_v);
        res_v = _mm256_add_epi64(res_v, prod_v);

        // Store the last elements with mask (if MSB of mask is set to 0 we load value of 0 and dont trigger a
        // fault)
        _mm256_maskstore_epi64((long long *)&res_values[max_cols], mask, res_v);
    }
}
#endif

template <typename RT, typename MT, typename VT> struct Gemv<DenseMatrix<RT>, DenseMatrix<MT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<RT> *&res, const DenseMatrix<MT> *mat, const DenseMatrix<VT> *vec, DCTX(ctx)) {
        const size_t lhs_nr_row = mat->getNumRows();
        const size_t lhs_nr_col = mat->getNumCols();
        const size_t rhs_nr_row = vec->getNumRows();
        const size_t rhs_nr_col = vec->getNumCols();

        if (rhs_nr_col != 1)
            throw std::runtime_error(std::format("Rhs is not a vec: x[{}x{}]", rhs_nr_row, rhs_nr_col));

        // normally we would check nr of col of matrix == nr of row of vector
        // as we transpose we need to check: nr of row of matrix == nr of row of vector
        if (lhs_nr_row != rhs_nr_row)
            throw std::runtime_error(
                std::format("Gemv[A @ x] - #cols of matrix and #rows of vector must be the: matrix[{}x{}], vec[{}x{}]",
                            lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col));

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<RT>>(lhs_nr_col, 1, false);

        ctx->logger->info("gemv_optimized(A[{},{}], x[{},{}])", lhs_nr_row, lhs_nr_col, rhs_nr_row, rhs_nr_col);

        const MT *mat_values = mat->getValues();
        const size_t mat_skip = mat->getRowSkip();

        const VT *vec_values = vec->getValues();

        RT *res_values = res->getValues();

        const size_t num_rows = lhs_nr_row;
        const size_t num_cols = lhs_nr_col;

        // As we unroll the loop manually (which helps the compilers autovectorizer) we have a tail. Here we compute the
        // size of the tail
        const size_t mat_col_vec_max = num_cols - (num_cols % 4);

        memset(res_values, VT(0), sizeof(RT) * num_cols);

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
};

// ----------------------------------------------------------------------------
// DenseMatrix <- CSRMatrix @ DenseMatrix (vector)
// ----------------------------------------------------------------------------

template <typename VT> struct Gemv<DenseMatrix<VT>, CSRMatrix<VT>, DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, const CSRMatrix<VT> *mat, const DenseMatrix<VT> *vec, DCTX(ctx)) {
        const size_t nr1 = mat->getNumRows();
        [[maybe_unused]] const size_t nc1 = mat->getNumCols();

        [[maybe_unused]] const size_t nr2 = vec->getNumRows();
        const size_t nc2 = vec->getNumCols();

        if (nc1 != nr2) {
            throw std::runtime_error("Gemv - #cols of mat and #rows of vec must be the same");
        }

        if (res == nullptr)
            res = DataObjectFactory::create<DenseMatrix<VT>>(nr1, nc2, false);

        const VT *valuesRhs = vec->getValues();
        VT *valuesRes = res->getValues();

        const size_t rowSkipRhs = vec->getRowSkip();
        const size_t rowSkipRes = res->getRowSkip();

        memset(valuesRes, VT(0), sizeof(VT) * nr1 * nc2);
        for (size_t r = 0; r < nr1; r++) {
            const size_t rowNumNonZeros = mat->getNumNonZeros(r);
            const size_t *rowColIdxs = mat->getColIdxs(r);
            const VT *rowValues = mat->getValues(r);

            const size_t rowIdxRes = r * rowSkipRes;
            for (size_t i = 0; i < rowNumNonZeros; i++) {
                const size_t c = rowColIdxs[i];
                const size_t rowIdxRhs = c * rowSkipRhs;

                for (size_t j = 0; j < nc2; j++) {
                    valuesRes[rowIdxRes + j] += rowValues[i] * valuesRhs[rowIdxRhs + j];
                }
            }
        }
    }
};

#endif // SRC_RUNTIME_LOCAL_KERNELS_GEMV_H
