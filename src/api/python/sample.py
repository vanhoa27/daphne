# sample for using kernel extensions inside a python script, should be invoked with:
# DAPHNE_KERNEL_EXT=$(git rev-parse --show-toplevel)/contrib/lde-matmul/matmulKernel-root.json python3 sample.py

from daphne.context.daphne_context import DaphneContext
from daphne.operator.nodes.matrix import Matrix
import numpy as np

dc = DaphneContext()

# Create data in numpy.
a = np.arange(8.0, dtype=np.float32).reshape((2, 4))

# Transfer data to DaphneLib (lazily evaluated).
X = dc.from_numpy(a)
assert isinstance(X, Matrix)

print("How DAPHNE sees the data from numpy:")
X.print().compute()

print("syrk: ")
print(X.syrk().compute())
print("syrk::syrkFloat: ")
print(X.syrk("::syrkFloat").compute())


print("matMul: ")
print(X.gemm(X.transpose()).compute())
print("matMul::generic_mat_mul: ")
print(X.gemm(X.transpose(), affinity="::generic_mat_mul").compute())

# Add 100 to each value in X.
X = X + 100.0


# Compute in DAPHNE, transfer result back to Python.
print("\nResult of adding 100 to each value, back in Python:")
print(X.compute())
