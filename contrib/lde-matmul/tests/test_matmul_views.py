import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
from daphne.context.daphne_context import DaphneContext
from fixtures import context, seed

# DAPHNE's sliceRow/sliceCol kernels exist only for these value types, so only
# they can reach the GEMM kernel as a view.
DTYPES = [
    ("float", np.float32),
    ("double", np.float64),
    ("int64_t", np.int64),
    ("uint64_t", np.uint64),
]

TRANS = [(False, False), (False, True), (True, False), (True, True)]


def _gemm_techniques() -> list[str]:
    manifest = Path(
        os.environ.get("DAPHNE_KERNEL_EXT", Path(__file__).parents[1] / "matmulKernel-root.json")
    )
    names = (e["kernelFuncName"] for e in json.loads(manifest.read_text()) if e["opMnemonic"] == "matMul")
    return sorted({m.group(1) for n in names if (m := re.fullmatch(r"gemm_(\w+?)__DenseMatrix_float", n))})


# Logical op(A) is M x K, op(B) is K x N. Odd sizes, offsets and parents wider
# than the slices make rowSkip differ from numCols and the view start nonzero.
M, K, N = 20, 19, 21
LHS_PARENT, LHS_OFFSET = (37, 53), (3, 5)
RHS_PARENT, RHS_OFFSET = (41, 47), (2, 7)


def _random(rng, shape, np_dtype):
    if np.issubdtype(np_dtype, np.integer):
        return rng.integers(0, 100, size=shape, dtype=np_dtype)
    return rng.random(shape, dtype=np_dtype)


@pytest.mark.parametrize("technique", _gemm_techniques())
@pytest.mark.parametrize("transa,transb", TRANS)
@pytest.mark.parametrize("daphne_dtype,np_dtype", DTYPES)
def test_matmul_view_inputs(
    context: DaphneContext, seed: int, technique, transa, transb, daphne_dtype, np_dtype
):
    rng = np.random.default_rng(seed)
    lhs_parent = _random(rng, LHS_PARENT, np_dtype)
    rhs_parent = _random(rng, RHS_PARENT, np_dtype)

    lhs_rows, lhs_cols = (K, M) if transa else (M, K)
    rhs_rows, rhs_cols = (N, K) if transb else (K, N)
    lr, lc = LHS_OFFSET
    rr, rc = RHS_OFFSET

    # Slice on the DAPHNE side: from_numpy only passes a base pointer and the
    # shape, so a NumPy slice would arrive as the wrong contiguous data.
    lhs = context.from_numpy(lhs_parent)[lr : lr + lhs_rows, lc : lc + lhs_cols]
    rhs = context.from_numpy(rhs_parent)[rr : rr + rhs_rows, rc : rc + rhs_cols]
    res = lhs.gemm(
        rhs,
        transA=transa,
        transB=transb,
        affinity=f"::gemm_{technique}__DenseMatrix_{daphne_dtype}",
    ).compute()

    a = lhs_parent[lr : lr + lhs_rows, lc : lc + lhs_cols]
    b = rhs_parent[rr : rr + rhs_rows, rc : rc + rhs_cols]
    expected = (a.T if transa else a) @ (b.T if transb else b)

    assert res.shape == (M, N)
    if np.issubdtype(np_dtype, np.integer):
        assert np.array_equal(res, expected)
    else:
        assert np.allclose(res, expected, rtol=1e-4)
