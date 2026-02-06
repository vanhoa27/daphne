from daphne.context.daphne_context import DaphneContext
import numpy as np
from fixtures import context, seed


def test_gemv_identity(context: DaphneContext, seed: int):
    m1 = np.identity(100, dtype=np.int32)
    v1 = np.identity(10, dtype=np.int32).reshape((100, 1))

    res = context.from_numpy(m1).gemv(context.from_numpy(v1)).compute()
    np_res = np.dot(np.transpose(m1), v1)

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_gemv_float_with_daphne(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.float32)
        v1 = rng.random([100, 1], dtype=np.float32)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity="::gemv_optimized__DenseMatrix_float__DenseMatrix_float__DenseMatrix_float",
            )
            .compute()
        )
        res2 = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity="::_gemv__DenseMatrix_float__DenseMatrix_float__DenseMatrix_float",
            )
            .compute()
        )
        np_res = np.dot(np.transpose(m1), v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)

        # check that is like the original impl
        assert isinstance(res2, np.ndarray)
        assert res2.shape == np_res.shape
        assert np.allclose(res2, np_res)


def test_gemv_all_types(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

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
            m1 = rng.integers(100, size=(100, 100), dtype=np_dtype)
            v1 = rng.integers(100, size=(100, 1), dtype=np_dtype)
        else:
            m1 = rng.random([100, 100], dtype=np_dtype)
            v1 = rng.random([100, 1], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity=f"::gemv_optimized__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = np.dot(np.transpose(m1), v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


# to test tails
def test_gemv_all_types_non_aligned(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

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
            m1 = rng.integers(100, size=(142, 100), dtype=np_dtype)
            v1 = rng.integers(100, size=(142, 1), dtype=np_dtype)
        else:
            m1 = rng.random([142, 100], dtype=np_dtype)
            v1 = rng.random([142, 1], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity=f"::gemv_optimized__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = np.dot(np.transpose(m1), v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_all_types_non_square(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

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
            m1 = rng.integers(100, size=(100, 400), dtype=np_dtype)
            v1 = rng.integers(100, size=(100, 1), dtype=np_dtype)
        else:
            m1 = rng.random([100, 400], dtype=np_dtype)
            v1 = rng.random([100, 1], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity=f"::gemv_optimized__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = np.dot(np.transpose(m1), v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


# to test tails
def test_gemv_all_types_non_square_non_aligned(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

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
            m1 = rng.integers(100, size=(209, 215), dtype=np_dtype)
            v1 = rng.integers(100, size=(209, 1), dtype=np_dtype)
        else:
            m1 = rng.random([209, 215], dtype=np_dtype)
            v1 = rng.random([209, 1], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity=f"::gemv_optimized__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = np.dot(np.transpose(m1), v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)
