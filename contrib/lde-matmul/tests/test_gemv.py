from daphne.context.daphne_context import DaphneContext
import numpy as np
from fixtures import context, seed


def test_gemv_identity(context: DaphneContext, seed: int):
    m1 = np.identity(100, dtype=np.int32)
    v1 = np.identity(10, dtype=np.int32).reshape((100, 1))

    res = context.from_numpy(m1).gemv(context.from_numpy(v1)).compute()
    np_res = np.dot(m1, v1)

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_gemv_identity_2(context: DaphneContext, seed: int):
    v1 = np.identity(10, dtype=np.int32).reshape((1, 100))
    m1 = np.identity(100, dtype=np.int32)

    res = context.from_numpy(v1).gemv(context.from_numpy(m1)).compute()
    np_res = np.dot(v1, m1)

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_gemv_random_int32(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.integers(100, size=(100, 100), dtype=np.int32)
        v1 = rng.integers(100, size=(100, 1), dtype=np.int32)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity="::gemv_optimized__DenseMatrix_int32_t__DenseMatrix_int32_t__DenseMatrix_int32_t",
            )
            .compute()
        )
        np_res = np.dot(m1, v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_random_int32_2(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        v1 = rng.integers(100, size=(1, 100), dtype=np.int32)
        m1 = rng.integers(100, size=(100, 100), dtype=np.int32)

        res = (
            context.from_numpy(v1)
            .gemv(
                context.from_numpy(m1),
                affinity="::gemv_optimized__DenseMatrix_int32_t__DenseMatrix_int32_t__DenseMatrix_int32_t",
            )
            .compute()
        )
        np_res = np.dot(v1, m1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_random_int64(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.integers(100, size=(100, 100), dtype=np.int64)
        v1 = rng.integers(100, size=(100, 1), dtype=np.int64)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity="::gemv_optimized__DenseMatrix_int64_t__DenseMatrix_int64_t__DenseMatrix_int64_t",
            )
            .compute()
        )
        np_res = np.dot(m1, v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_random_int64_2(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        v1 = rng.integers(100, size=(1, 100), dtype=np.int64)
        m1 = rng.integers(100, size=(100, 100), dtype=np.int64)

        res = (
            context.from_numpy(v1)
            .gemv(
                context.from_numpy(m1),
                affinity="::gemv_optimized__DenseMatrix_int64_t__DenseMatrix_int64_t__DenseMatrix_int64_t",
            )
            .compute()
        )
        np_res = np.dot(v1, m1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_random_double(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([10, 10], dtype=np.float64)
        v1 = rng.random([10, 1], dtype=np.float64)

        res = (
            context.from_numpy(m1)
            .gemv(
                context.from_numpy(v1),
                affinity="::gemv_optimized__DenseMatrix_double__DenseMatrix_double__DenseMatrix_double",
            )
            .compute()
        )
        np_res = np.dot(m1, v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_random_double_2(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        v1 = rng.random([1, 10], dtype=np.float64)
        m1 = rng.random([10, 10], dtype=np.float64)

        res = (
            context.from_numpy(v1)
            .gemv(
                context.from_numpy(m1),
                affinity="::gemv_optimized__DenseMatrix_double__DenseMatrix_double__DenseMatrix_double",
            )
            .compute()
        )
        np_res = np.dot(v1, m1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_random(context: DaphneContext, seed: int):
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
        np_res = np.dot(m1, v1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_gemv_random_2(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        v1 = rng.random([1, 100], dtype=np.float32)
        m1 = rng.random([100, 100], dtype=np.float32)

        res = (
            context.from_numpy(v1)
            .gemv(
                context.from_numpy(m1),
                affinity="::gemv_optimized__DenseMatrix_float__DenseMatrix_float__DenseMatrix_float",
            )
            .compute()
        )
        np_res = np.dot(v1, m1)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)
