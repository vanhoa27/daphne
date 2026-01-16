#pragma once

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

extern "C" {
void syrkFloat(DenseMatrix<float> *&res, const DenseMatrix<float> *arg, bool transLeft, int kId, DCTX(ctx));
}
