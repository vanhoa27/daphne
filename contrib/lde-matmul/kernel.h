#ifndef LDE_KERNEL_H
#define LDE_KERNEL_H

#include <runtime/local/datastructures/DenseMatrix.h>

#include <immintrin.h> // for the SIMD-enabled kernel
#include <iostream>
#include <stdexcept>

void mySumSeq(float *res, const DenseMatrix<float> *arg, DaphneContext *ctx);

#endif
