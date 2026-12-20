from daphne.context.daphne_context import DaphneContext
import numpy as np
import pytest
from fixtures import context, seed


def test_syrk_identity(context: DaphneContext, seed: int):
    m1 = np.identity(100, dtype=np.float32)

    res = context.from_numpy(m1).syrk("::syrk_optimized__DenseMatrix_float").compute()
    np_res = m1.T @ m1

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_syrk_random(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    # expensive? how about N-times expensive!
    for _ in range(4):
        for (
            daphne_dtype,
            np_dtype,
        ) in [
            ("float", np.float32),
            ("double", np.float64),
            ("int64_t", np.int64),
            ("int32_t", np.int32),
            ("int8_t", np.int8),
            ("uint64_t", np.uint64),
            ("uint8_t", np.uint8),
            ("uint32_t", np.uint32),
        ]:
            if "int" in daphne_dtype:
                m1 = rng.integers(0, 100, size=(100, 100), dtype=np_dtype)
            else:
                m1 = rng.random([100, 100], dtype=np_dtype)

            res = (
                context.from_numpy(m1)
                .syrk(f"::syrk_optimized__DenseMatrix_{daphne_dtype}")
                .compute()
            )
            np_res = m1.T @ m1

            assert isinstance(res, np.ndarray)
            assert res.shape == np_res.shape
            assert np.allclose(res, np_res)


def test_syrk_random_small_unaligned(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for i in range(11, 99, 11):
        for (
            daphne_dtype,
            np_dtype,
        ) in [
            ("float", np.float32),
            ("double", np.float64),
            ("int64_t", np.int64),
            ("int32_t", np.int32),
            ("int8_t", np.int8),
            ("uint64_t", np.uint64),
            ("uint8_t", np.uint8),
            ("uint32_t", np.uint32),
        ]:
            if "int" in daphne_dtype:
                m1 = rng.integers(0, 100, size=(i, i), dtype=np_dtype)
            else:
                m1 = rng.random([i, i], dtype=np_dtype)

            # The DSL builtin always passes transLeft=true, so only t(A) @ A is
            # reachable from here.
            res = (
                context.from_numpy(m1)
                .syrk(f"::syrk_optimized__DenseMatrix_{daphne_dtype}")
                .compute()
            )
            np_res = m1.T @ m1

            assert isinstance(res, np.ndarray)
            assert res.shape == np_res.shape
            assert np.allclose(res, np_res)


# DAPHNE's sliceRow/sliceCol kernels exist only for these value types, so only
# they can reach the SYRK kernel as a view.
@pytest.mark.parametrize(
    "daphne_dtype,np_dtype",
    [("float", np.float32), ("double", np.float64), ("int64_t", np.int64), ("uint64_t", np.uint64)],
)
def test_syrk_view_input(context: DaphneContext, seed: int, daphne_dtype, np_dtype):
    rng = np.random.default_rng(seed)
    if np.issubdtype(np_dtype, np.integer):
        parent = rng.integers(0, 100, size=(61, 53), dtype=np_dtype)
    else:
        parent = rng.random((61, 53), dtype=np_dtype)

    # A non-square slice with an offset: rowSkip 53 differs from numCols 23.
    rows, cols = slice(4, 45), slice(6, 29)
    # Slice on the DAPHNE side: from_numpy drops NumPy strides.
    res = (
        context.from_numpy(parent)[rows.start : rows.stop, cols.start : cols.stop]
        .syrk(f"::syrk_optimized__DenseMatrix_{daphne_dtype}")
        .compute()
    )
    a = parent[rows, cols]
    np_res = a.T @ a

    assert res.shape == np_res.shape
    if np.issubdtype(np_dtype, np.integer):
        assert np.array_equal(res, np_res)
    else:
        assert np.allclose(res, np_res, rtol=1e-4)
