# Correctness tests

This python package contains a set of [pytest](https://docs.pytest.org/en/stable/index.html) tests for testing the correctness of `syrk`, `gemm` and `gemv` kernels.
The reference for our kernels in [numpy](https://numpy.org/).

The project uses [`uv`](https://docs.astral.sh/uv/) for dependency management, to run the tests:

1. sync dependencies with `uv`: `uv sync`
2. (if you don't use [`direnv`](https://direnv.net/)) configure kernel extension manifest path: `export DAPHNE_KERNEL_EXT=$(git rev-parse --show-toplevel)/contrib/lde-matmul/matmulKernel-root.json`
3. run tests: `uv run pytest`

## Further Notes

- the tests always run without the vectorized engine: `conftest.py` clears
  `VEC_ENABLED`. Leave it unset; any value, `0` included, enables `--vec`.
  The kernels handle multithreading themselves, so the engine only
  oversubscribes the cores, and it splits a transposed lhs wrongly, so TN and
  TT crash under `--vec`.
- `test_matmul_blocks.py` covers sizes that cross cache blocks in M, N and K,
  for every value type, with integers from the full value range. The benchmark
  only uses small values, so an integer kernel that drops high bits is caught
  here and nowhere else.
- several `pytest` runs can go in parallel: `conftest.py` gives each its own
  directory instead of DaphneLib's shared `~/.daphnelib`.
- `test_matmul_views.py` slices matrices on the DAPHNE side so the kernels get
  views (row skip larger than the column count). It covers only the value
  types DAPHNE has slice kernels for: double, float, int64 and uint64. Do not
  slice in NumPy: `from_numpy` drops strides. 
