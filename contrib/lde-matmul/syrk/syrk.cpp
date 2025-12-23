#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include <syrk.h>

#include <iostream>

extern "C" {
void syrkFloat(DenseMatrix<float> *&res, const DenseMatrix<float> *arg, bool transLeft, DCTX(ctx)) {
    std::cerr << "hello from syrk()" << std::endl;

    return;
}
}
