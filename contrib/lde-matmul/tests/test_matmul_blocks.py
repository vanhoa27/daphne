"""GEMM at sizes that cross cache blocks, for every value type.

The other suites stay inside one block for all types but float, so a bug in how
blocks are joined would pass them.
"""

from functools import lru_cache

import numpy as np
import pytest
from daphne.context.daphne_context import DaphneContext
from fixtures import context

DTYPES = {
    "float": np.float32,
    "double": np.float64,
    "int8_t": np.int8,
    "int32_t": np.int32,
    "int64_t": np.int64,
    "uint8_t": np.uint8,
    "uint32_t": np.uint32,
    "uint64_t": np.uint64,
}

TRANS = [(False, False), (False, True), (True, False), (True, True)]

# The ladder techniques are left out: they do not block all three loops, and
# the naive ones would dominate the run time.
TECHNIQUES = ["optimized", "blis_lhs_shared", "tuned"]

# (M, N, K). Prime or odd, so every tile and block size leaves a remainder. The
# first crosses several blocks in all three dimensions at once. The others push
# one dimension past any plausible block size, not only past today's MC = 160,
# KC = 512 and NC = 1600, which the tuned kernel is free to change.
SHAPES = [(331, 1733, 1051), (5003, 67, 45), (37, 9001, 61), (29, 43, 5003)]

# M and N each run through the remainders of any tile up to 32 wide.
EDGES = [(s, 34 - s, 7) for s in range(1, 34)]


def _random(rng, shape, dtype):
    if np.issubdtype(dtype, np.integer):
        # The full range: a kernel that drops the high half of the operands is
        # still right on small values, which is all the benchmark uses.
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, size=shape, dtype=dtype, endpoint=True)
    return (2 * rng.random(shape) - 1).astype(dtype)


@lru_cache(maxsize=1)
def _case(shape, daphne_dtype):
    """op(A), op(B), the reference result and the allowed error per element."""
    dtype = DTYPES[daphne_dtype]
    m, n, k = shape
    rng = np.random.default_rng(4)
    a = _random(rng, (m, k), dtype)
    b = _random(rng, (k, n), dtype)
    if np.issubdtype(dtype, np.integer):
        return a, b, a @ b, None
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    # Standard forward error bound of a length-k dot product, for any summation
    # order. For double the reference carries the same error, hence the 2.
    bound = 2 * (k + 2) * np.finfo(dtype).eps * (np.abs(a64) @ np.abs(b64))
    return a, b, a64 @ b64, bound


def _check(context, shape, daphne_dtype, technique, transa, transb):
    a, b, expected, bound = _case(shape, daphne_dtype)
    # from_numpy hands over a base pointer only, so transposed operands must be
    # contiguous copies, and must stay referenced until compute() returns.
    lhs = np.ascontiguousarray(a.T) if transa else a
    rhs = np.ascontiguousarray(b.T) if transb else b
    res = (
        context.from_numpy(lhs)
        .gemm(
            context.from_numpy(rhs),
            transA=transa,
            transB=transb,
            affinity=f"::gemm_{technique}__DenseMatrix_{daphne_dtype}",
        )
        .compute()
    )

    assert res.shape == expected.shape
    # Negated so that NaN counts as wrong.
    wrong = res != expected if bound is None else ~(np.abs(res - expected) <= bound)
    if wrong.any():
        i, j = np.argwhere(wrong)[0]
        pytest.fail(
            f"{wrong.sum()} of {wrong.size} elements wrong, first at [{i}, {j}]: "
            f"{res[i, j]} instead of {expected[i, j]}"
        )


# Decorators apply bottom up: shape and type vary slowest, which keeps _case
# at one cached entry.
@pytest.mark.parametrize("technique", TECHNIQUES)
@pytest.mark.parametrize("transa,transb", TRANS)
@pytest.mark.parametrize("daphne_dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matmul_across_blocks(context: DaphneContext, shape, daphne_dtype, transa, transb, technique):
    _check(context, shape, daphne_dtype, technique, transa, transb)


@pytest.mark.parametrize("technique", TECHNIQUES)
@pytest.mark.parametrize("daphne_dtype", DTYPES)
def test_matmul_tile_edges(context: DaphneContext, daphne_dtype, technique):
    for i, shape in enumerate(EDGES):
        # Rotating the transpose case instead of crossing it keeps this at 33
        # runs per type; the test above crosses them all.
        _check(context, shape, daphne_dtype, technique, *TRANS[i % 4])
