# Correctness tests

This python package contains a set of [pytest](https://docs.pytest.org/en/stable/index.html) tests for testing the correctness of `syrk`, `gemm` and `gemv` kernels.
The reference for our kernels in [numpy](https://numpy.org/).

The project uses [`uv`](https://docs.astral.sh/uv/) for dependency management, to run the tests:

1. sync dependencies with `uv`: `uv sync`
2. (if you don't use [`direnv`](https://direnv.net/)) configure kernel extension manifest path: `export DAPHNE_KERNEL_EXT=$(git rev-parse --show-toplevel)/contrib/lde-matmul/matmulKernel-root.json`
3. run tests: `uv run pytests`
