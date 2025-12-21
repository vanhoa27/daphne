#include <runtime/local/datastructures/DenseMatrix.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h> // for the SIMD-enabled kernel
#include <iostream>
#include <stdexcept>

class DaphneContext;

extern "C" {
void countBool(int64_t *res, const DenseMatrix<bool> *arg, DaphneContext *ctx) {
    std::cerr << "hello from countBool()" << std::endl;

    // Validation.
    const size_t numCells = arg->getNumRows() * arg->getNumCols();
    if (numCells % 8)
        throw std::runtime_error("for simplicity, the number of cells must be "
                                 "a multiple of 8");
    if (arg->getNumCols() != arg->getRowSkip())
        throw std::runtime_error("for simplicity, the argument must not be "
                                 "a column segment of another matrix");

    if (sizeof(bool) != sizeof(int8_t) && (sizeof(int8_t) * 32) == sizeof(__m256i))
        throw std::runtime_error("only architectures were booleans are single-byte sized are supported");

    // pseudo __m256i* as epi8, unaligned because DenseMatrix does not guarantee alignment
    const __m256i *valuesArg = reinterpret_cast<const __m256i *>(arg->getValues());
    __m256i acc = _mm256_setzero_si256();

    *res = 0;

    // booleans are only specified to be either true or false (not always 1/0)
    // this mask splats true to as int8, this can then be compared with one the vec of booleans
    // to get normalized values
    __m256i true_vec = _mm256_set1_epi8(true);
    // the result of _mm256_cmpeq_epi8 for matching values is 0xFF, we AND this with 0x1 ..
    __m256i int_result_vec = _mm256_set1_epi8(1);
    // and the sum it up with acc
    // NOTE: we use AND instead of DIV because DIV is slower and forces a sequential flow

    // intermediate buffer for extracting one __m256i worth of integers
    int8_t *buffer = reinterpret_cast<int8_t *>(aligned_alloc(32, 32 * sizeof(int8_t)));

    for (size_t i = 0, j = 0; i < numCells / 8;) {
        // iteration where epi8 can be maximized, to avoid overflow we accumulate
        if (j == std::numeric_limits<int8_t>::max()) {
            _mm256_stream_si256(reinterpret_cast<__m256i *>(buffer), acc);

            for (size_t b = 0; b < 32; b++) {
                *res += buffer[b];
            }

            acc = _mm256_setzero_si256();
            j = 0;
        }

        // acc = acc + ([1...] & ([true...] == [arg[i:i+32]...]))
        acc = _mm256_add_epi8(
            acc, _mm256_and_si256(int_result_vec, _mm256_cmpeq_epi8(true_vec, _mm256_lddqu_si256(valuesArg))));
        valuesArg += 1;

        i++;
        j++;
    }

    // horizontally sum the accumulator and write to res
    _mm256_stream_si256(reinterpret_cast<__m256i *>(buffer), acc);

    for (size_t b = 0; b < 32; b++) {
        *res += buffer[b];
    }

    free(buffer);
}
}
