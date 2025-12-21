#ifndef LDE_KERNEL_H
#define LDE_KERNEL_H

#include <runtime/local/datastructures/DenseMatrix.h>

#include <immintrin.h> // for the SIMD-enabled kernel
#include <iostream>
#include <stdexcept>

void countBool(int64_t *res, const DenseMatrix<bool> *arg, DaphneContext *ctx);

#endif
