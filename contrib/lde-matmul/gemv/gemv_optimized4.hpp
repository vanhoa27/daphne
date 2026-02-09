#pragma once

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

// IDEA(gemv optimized 4): loop rolling with size better mapping to avx2/ AVX512

#if defined(__AVX512F__)
template <class VT>
inline void generic_gemv_optimized4(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    const size_t mat_col_vec_max = num_cols - (num_cols % 8);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 8) {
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
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#else
// base case for `int64_t`, `uint64_t`, `double`
template <class VT>
inline void generic_gemv_optimized4(DenseMatrix<VT> *&res, const DenseMatrix<VT> *mat, const DenseMatrix<VT> *vec) {
    const VT *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const VT *vec_values = vec->getValues();

    VT *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();

    const size_t mat_col_vec_max = num_cols - (num_cols % 4);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const VT vv = vec_values[mat_row];

        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 4) {
            res_values[mat_col] += mat_values[mat_row * mat_skip + mat_col] * vv;
            res_values[mat_col + 1] += mat_values[mat_row * mat_skip + mat_col + 1] * vv;
            res_values[mat_col + 2] += mat_values[mat_row * mat_skip + mat_col + 2] * vv;
            res_values[mat_col + 3] += mat_values[mat_row * mat_skip + mat_col + 3] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) // IF we have AVX512 (with right extension) available
template <>
inline void generic_gemv_optimized4(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                    const DenseMatrix<int8_t> *vec) {

    const int8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *vec_values = vec->getValues();

    int8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 64);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int8_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 64) {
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
            res_values[mat_col + 32] += mat_values[mat_row * mat_skip + mat_col + 32] * vv;
            res_values[mat_col + 33] += mat_values[mat_row * mat_skip + mat_col + 33] * vv;
            res_values[mat_col + 34] += mat_values[mat_row * mat_skip + mat_col + 34] * vv;
            res_values[mat_col + 35] += mat_values[mat_row * mat_skip + mat_col + 35] * vv;
            res_values[mat_col + 36] += mat_values[mat_row * mat_skip + mat_col + 36] * vv;
            res_values[mat_col + 37] += mat_values[mat_row * mat_skip + mat_col + 37] * vv;
            res_values[mat_col + 38] += mat_values[mat_row * mat_skip + mat_col + 38] * vv;
            res_values[mat_col + 39] += mat_values[mat_row * mat_skip + mat_col + 39] * vv;
            res_values[mat_col + 40] += mat_values[mat_row * mat_skip + mat_col + 40] * vv;
            res_values[mat_col + 40] += mat_values[mat_row * mat_skip + mat_col + 41] * vv;
            res_values[mat_col + 42] += mat_values[mat_row * mat_skip + mat_col + 42] * vv;
            res_values[mat_col + 43] += mat_values[mat_row * mat_skip + mat_col + 43] * vv;
            res_values[mat_col + 44] += mat_values[mat_row * mat_skip + mat_col + 44] * vv;
            res_values[mat_col + 45] += mat_values[mat_row * mat_skip + mat_col + 45] * vv;
            res_values[mat_col + 46] += mat_values[mat_row * mat_skip + mat_col + 46] * vv;
            res_values[mat_col + 47] += mat_values[mat_row * mat_skip + mat_col + 47] * vv;
            res_values[mat_col + 48] += mat_values[mat_row * mat_skip + mat_col + 48] * vv;
            res_values[mat_col + 49] += mat_values[mat_row * mat_skip + mat_col + 49] * vv;
            res_values[mat_col + 50] += mat_values[mat_row * mat_skip + mat_col + 50] * vv;
            res_values[mat_col + 51] += mat_values[mat_row * mat_skip + mat_col + 51] * vv;
            res_values[mat_col + 52] += mat_values[mat_row * mat_skip + mat_col + 52] * vv;
            res_values[mat_col + 53] += mat_values[mat_row * mat_skip + mat_col + 53] * vv;
            res_values[mat_col + 54] += mat_values[mat_row * mat_skip + mat_col + 54] * vv;
            res_values[mat_col + 55] += mat_values[mat_row * mat_skip + mat_col + 55] * vv;
            res_values[mat_col + 56] += mat_values[mat_row * mat_skip + mat_col + 56] * vv;
            res_values[mat_col + 57] += mat_values[mat_row * mat_skip + mat_col + 57] * vv;
            res_values[mat_col + 58] += mat_values[mat_row * mat_skip + mat_col + 58] * vv;
            res_values[mat_col + 59] += mat_values[mat_row * mat_skip + mat_col + 59] * vv;
            res_values[mat_col + 60] += mat_values[mat_row * mat_skip + mat_col + 60] * vv;
            res_values[mat_col + 61] += mat_values[mat_row * mat_skip + mat_col + 61] * vv;
            res_values[mat_col + 62] += mat_values[mat_row * mat_skip + mat_col + 62] * vv;
            res_values[mat_col + 63] += mat_values[mat_row * mat_skip + mat_col + 63] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#else
template <>
inline void generic_gemv_optimized4(DenseMatrix<int8_t> *&res, const DenseMatrix<int8_t> *mat,
                                    const DenseMatrix<int8_t> *vec) {

    const int8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int8_t *vec_values = vec->getValues();

    int8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int8_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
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
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) // IF we have AVX512 (with right extension) available
template <>
inline void generic_gemv_optimized4(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                                    const DenseMatrix<uint8_t> *vec) {

    const uint8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint8_t *vec_values = vec->getValues();

    uint8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 64);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const uint8_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 64) {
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
            res_values[mat_col + 32] += mat_values[mat_row * mat_skip + mat_col + 32] * vv;
            res_values[mat_col + 33] += mat_values[mat_row * mat_skip + mat_col + 33] * vv;
            res_values[mat_col + 34] += mat_values[mat_row * mat_skip + mat_col + 34] * vv;
            res_values[mat_col + 35] += mat_values[mat_row * mat_skip + mat_col + 35] * vv;
            res_values[mat_col + 36] += mat_values[mat_row * mat_skip + mat_col + 36] * vv;
            res_values[mat_col + 37] += mat_values[mat_row * mat_skip + mat_col + 37] * vv;
            res_values[mat_col + 38] += mat_values[mat_row * mat_skip + mat_col + 38] * vv;
            res_values[mat_col + 39] += mat_values[mat_row * mat_skip + mat_col + 39] * vv;
            res_values[mat_col + 40] += mat_values[mat_row * mat_skip + mat_col + 40] * vv;
            res_values[mat_col + 40] += mat_values[mat_row * mat_skip + mat_col + 41] * vv;
            res_values[mat_col + 42] += mat_values[mat_row * mat_skip + mat_col + 42] * vv;
            res_values[mat_col + 43] += mat_values[mat_row * mat_skip + mat_col + 43] * vv;
            res_values[mat_col + 44] += mat_values[mat_row * mat_skip + mat_col + 44] * vv;
            res_values[mat_col + 45] += mat_values[mat_row * mat_skip + mat_col + 45] * vv;
            res_values[mat_col + 46] += mat_values[mat_row * mat_skip + mat_col + 46] * vv;
            res_values[mat_col + 47] += mat_values[mat_row * mat_skip + mat_col + 47] * vv;
            res_values[mat_col + 48] += mat_values[mat_row * mat_skip + mat_col + 48] * vv;
            res_values[mat_col + 49] += mat_values[mat_row * mat_skip + mat_col + 49] * vv;
            res_values[mat_col + 50] += mat_values[mat_row * mat_skip + mat_col + 50] * vv;
            res_values[mat_col + 51] += mat_values[mat_row * mat_skip + mat_col + 51] * vv;
            res_values[mat_col + 52] += mat_values[mat_row * mat_skip + mat_col + 52] * vv;
            res_values[mat_col + 53] += mat_values[mat_row * mat_skip + mat_col + 53] * vv;
            res_values[mat_col + 54] += mat_values[mat_row * mat_skip + mat_col + 54] * vv;
            res_values[mat_col + 55] += mat_values[mat_row * mat_skip + mat_col + 55] * vv;
            res_values[mat_col + 56] += mat_values[mat_row * mat_skip + mat_col + 56] * vv;
            res_values[mat_col + 57] += mat_values[mat_row * mat_skip + mat_col + 57] * vv;
            res_values[mat_col + 58] += mat_values[mat_row * mat_skip + mat_col + 58] * vv;
            res_values[mat_col + 59] += mat_values[mat_row * mat_skip + mat_col + 59] * vv;
            res_values[mat_col + 60] += mat_values[mat_row * mat_skip + mat_col + 60] * vv;
            res_values[mat_col + 61] += mat_values[mat_row * mat_skip + mat_col + 61] * vv;
            res_values[mat_col + 62] += mat_values[mat_row * mat_skip + mat_col + 62] * vv;
            res_values[mat_col + 63] += mat_values[mat_row * mat_skip + mat_col + 63] * vv;
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#else
template <>
inline void generic_gemv_optimized4(DenseMatrix<uint8_t> *&res, const DenseMatrix<uint8_t> *mat,
                                    const DenseMatrix<uint8_t> *vec) {

    const uint8_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint8_t *vec_values = vec->getValues();

    uint8_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 32);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const uint8_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 32) {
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
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#endif

#if defined(__AVX512F__)
template <>
inline void generic_gemv_optimized4(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                    const DenseMatrix<int32_t> *vec) {

    const int32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *vec_values = vec->getValues();

    int32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 16);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int32_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 16) {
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
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#else
template <>
inline void generic_gemv_optimized4(DenseMatrix<int32_t> *&res, const DenseMatrix<int32_t> *mat,
                                    const DenseMatrix<int32_t> *vec) {

    const int32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const int32_t *vec_values = vec->getValues();

    int32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 8);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const int32_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 8) {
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
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#endif

#if defined(__AVX512F__)
template <>
inline void generic_gemv_optimized4(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                                    const DenseMatrix<uint32_t> *vec) {

    const uint32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint32_t *vec_values = vec->getValues();

    uint32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 16);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const uint32_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 16) {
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
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#else
template <>
inline void generic_gemv_optimized4(DenseMatrix<uint32_t> *&res, const DenseMatrix<uint32_t> *mat,
                                    const DenseMatrix<uint32_t> *vec) {

    const uint32_t *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const uint32_t *vec_values = vec->getValues();

    uint32_t *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 8);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const uint32_t vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 8) {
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
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#endif

#if defined(__AVX512F__)
template <>
inline void generic_gemv_optimized4(DenseMatrix<float> *&res, const DenseMatrix<float> *mat,
                                    const DenseMatrix<float> *vec) {

    const float *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const float *vec_values = vec->getValues();

    float *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 16);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const float vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 16) {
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
        }

        // Tail
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#else
template <>
inline void generic_gemv_optimized4(DenseMatrix<float> *&res, const DenseMatrix<float> *mat,
                                    const DenseMatrix<float> *vec) {

    const float *mat_values = mat->getValues();
    const size_t mat_skip = mat->getRowSkip();

    const float *vec_values = vec->getValues();

    float *res_values = res->getValues();

    const size_t num_rows = mat->getNumRows();
    const size_t num_cols = mat->getNumCols();
    const size_t mat_col_vec_max = num_cols - (num_cols % 8);

    for (size_t mat_row{0}; mat_row < num_rows; ++mat_row) {
        const float vv = vec_values[mat_row];
        for (size_t mat_col{0}; mat_col < mat_col_vec_max; mat_col += 8) {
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
        for (size_t mat_col_remaining{mat_col_vec_max}; mat_col_remaining < num_cols; ++mat_col_remaining) {
            res_values[mat_col_remaining] += mat_values[mat_row * mat_skip + mat_col_remaining] * vv;
        }
    }
}
#endif
