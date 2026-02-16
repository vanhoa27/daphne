# sample for using kernel extensions inside a python script, should be invoked with:
# DAPHNE_KERNEL_EXT=$(git rev-parse --show-toplevel)/gemvKernel.json python3 sample.py

from daphne.context.daphne_context import DaphneContext
from daphne.operator.nodes.matrix import Matrix
import numpy as np

dc = DaphneContext()

rng = np.random.default_rng(4)

m1 = rng.integers(100, size=(15, 15), dtype=np.int8)
v1 = rng.integers(100, size=(15, 1), dtype=np.int8)


# Transfer data to DaphneLib (lazily evaluated).
X = dc.from_numpy(m1)
assert isinstance(X, Matrix)
Y = dc.from_numpy(v1)
assert isinstance(Y, Matrix)

print("How DAPHNE sees the data from numpy:")
X.print().compute()

print(X.gemv(Y).compute())

# Add 100 to each value in X.
X = X + 100.0


# Compute in DAPHNE, transfer result back to Python.
print("\nResult of adding 100 to each value, back in Python:")
print(X.compute())
