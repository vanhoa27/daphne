#pragma once

#include "helper.hpp"
#include <cstdint>
#include <immintrin.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>

// IDEA(gemv optimized 6): use intrinsics + have a accumulator -> go over cols -> rows
// NOTE: the loads could be swapped with a set1 but due to cache misses we wont pursue further

template <class VT>
inline void generic_gemv_optimized6(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    for (size_t mat_col{0}; mat_col < mat->getNumCols(); ++mat_col) {
        VT res = 0;
        for (size_t mat_row{0}; mat_row < mat->getNumRows(); ++mat_row) {
            res += mat_values[mat_row * mat_skip + mat_col] * vec_values[mat_row];
        }
        res_values[mat_col] = res;
    }
}

// avx2 -> 256 bits, int8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                    const DenseMatrix<int8_t> *vec) {

    const int8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *vec_values = vec->getValues();

    int8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t col_aligned = num_cols - (num_cols % 32);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 32) {
        __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);
            const __m256i mulo = mul_int8(mat_v, vec_v);

            res_v = _mm256_add_epi8(res_v, mulo);
        }

        _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, uint8_t * 32 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                                    const DenseMatrix<uint8_t> *vec) {

    const uint8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint8_t *vec_values = vec->getValues();

    uint8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t col_aligned = num_cols - (num_cols % 32);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 32) {
        __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i vec_v = _mm256_set1_epi8(vec_values[mat_row]);
            const __m256i mulo = mul_int8(mat_v, vec_v);

            res_v = _mm256_add_epi8(res_v, mulo);
        }

        _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, int32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                    const DenseMatrix<int32_t> *vec) {

    const int32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *vec_values = vec->getValues();

    int32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t col_aligned = num_cols - (num_cols % 8);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 8) {
        __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);
            const __m256i mulo = _mm256_mullo_epi32(mat_v, vec_v);

            res_v = _mm256_add_epi32(res_v, mulo);
        }

        _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, uint32_t * 8 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                                    const DenseMatrix<uint32_t> *vec) {

    const uint32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint32_t *vec_values = vec->getValues();

    uint32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t col_aligned = num_cols - (num_cols % 8);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 8) {
        __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i vec_v = _mm256_set1_epi32(vec_values[mat_row]);
            const __m256i mulo = _mm256_mullo_epi32(mat_v, vec_v);

            res_v = _mm256_add_epi32(res_v, mulo);
        }

        _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, int64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<int64_t> *&res, const DenseMatrix<int64_t> *mat,
                                    const DenseMatrix<int64_t> *vec) {

    const int64_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int64_t *vec_values = vec->getValues();

    int64_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t col_aligned = num_cols - (num_cols % 4);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 4) {
        __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);
            const __m256i mulo = mul_int64(mat_v, vec_v);

            res_v = _mm256_add_epi64(res_v, mulo);
        }

        _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, uint64_t * 4 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<uint64_t> *&res, const DenseMatrix<uint64_t> *mat,
                                    const DenseMatrix<uint64_t> *vec) {

    const uint64_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint64_t *vec_values = vec->getValues();

    uint64_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t col_aligned = num_cols - (num_cols % 4);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 4) {
        __m256i res_v = _mm256_loadu_si256((const __m256i *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256i mat_v = _mm256_loadu_si256((const __m256i *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256i vec_v = _mm256_set1_epi64x(vec_values[mat_row]);
            const __m256i mulo = mul_int64(mat_v, vec_v);

            res_v = _mm256_add_epi64(res_v, mulo);
        }

        _mm256_storeu_si256((__m256i *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, float * 8 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<float> *&res, const DenseMatrix<float> *mat,
                                    const DenseMatrix<float> *vec) {

    const float *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const float *vec_values = vec->getValues();

    float *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    const size_t col_aligned = num_cols - (num_cols % 8);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 8) {
        __m256 res_v = _mm256_loadu_ps((const float *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256 mat_v = _mm256_loadu_ps((const float *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256 vec_v = _mm256_set1_ps(vec_values[mat_row]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_ps(mat_v, vec_v, res_v);
#else
            const __m256 prod_v = _mm256_mul_ps(mat_v, vec_v);
            res_v = _mm256_add_ps(res_v, prod_v);
#endif
        }

        _mm256_storeu_ps((float *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}

// avx2 -> 256 bits, double * 4 = 256 bits
template <>
inline void generic_gemv_optimized6(DenseMatrix<double> *&res, const DenseMatrix<double> *mat,
                                    const DenseMatrix<double> *vec) {

    const double *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const double *vec_values = vec->getValues();

    double *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t col_aligned = num_cols - (num_cols % 4);

    for (size_t mat_col{0}; mat_col < col_aligned; mat_col += 4) {
        __m256d res_v = _mm256_loadu_pd((const double *)&res_values[mat_col]);

        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            const __m256d mat_v = _mm256_loadu_pd((const double *)&mat_values[mat_row * mat_skip + mat_col]);
            const __m256d vec_v = _mm256_set1_pd(vec_values[mat_row]);

#if defined(__FMA__)
            res_v = _mm256_fmadd_pd(mat_v, vec_v, res_v);
#else
            const __m256d prod_v = _mm256_mul_pd(mat_v, vec_v);
            res_v = _mm256_add_pd(res_v, prod_v);
#endif
        }

        _mm256_storeu_pd((double *)&res_values[mat_col], res_v);
    }

    for (size_t mat_col_rem{col_aligned}; mat_col_rem < num_cols; ++mat_col_rem) {
        for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
            res_values[mat_col_rem] += mat_values[mat_row * mat_skip + mat_col_rem] * vec_values[mat_row];
        }
    }
}
