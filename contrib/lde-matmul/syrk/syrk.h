#ifndef LDE_CONTRIB_SYRK_H
#define LDE_CONTRIB_SYRK_H

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

extern "C" {
void syrkFloat(DenseMatrix<float> *&res, const DenseMatrix<float> *arg, bool transLeft, DCTX(ctx));
}

#endif
