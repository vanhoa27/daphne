from daphne.context.daphne_context import DaphneContext
import numpy as np
from fixtures import context, seed


def test_matmul_identity(context: DaphneContext, seed: int):
    m1 = np.identity(100, dtype=np.double)
    m2 = m1.copy()

    res = context.from_numpy(m1).gemm(context.from_numpy(m2)).compute()
    np_res = m1 @ m2

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_matmul_random_square_all_trans(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(5):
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
            # NN, NT, TN, TT
            for transa, transb in [
                (False, False),
                (False, True),
                (True, False),
                (True, True),
            ]:
                if "int" in daphne_dtype:
                    m1 = rng.integers(1, 100, size=(100, 100), dtype=np_dtype)
                    m2 = rng.integers(1, 100, size=(100, 100), dtype=np_dtype)
                else:
                    m1 = rng.random([100, 100], dtype=np_dtype)
                    m2 = rng.random([100, 100], dtype=np_dtype)

                res = (
                    context.from_numpy(m1)
                    .gemm(
                        context.from_numpy(m2),
                        transA=transa,
                        transB=transb,
                        affinity=f"::gemm_optimized__DenseMatrix_{daphne_dtype}",
                    )
                    .compute()
                )

                m1_v = m1.T if transa else m1
                m2_v = m2.T if transb else m2
                np_res = m1_v @ m2_v

                assert isinstance(res, np.ndarray)
                assert res.shape == np_res.shape
                assert np.allclose(res, np_res)


def test_matmul_random_rec_NN(context: DaphneContext, seed: int):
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
            m1 = rng.integers(1, 100, size=(100, 50), dtype=np_dtype)
            m2 = rng.integers(1, 100, size=(50, 100), dtype=np_dtype)
        else:
            m1 = rng.random([100, 50], dtype=np_dtype)
            m2 = rng.random([50, 100], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemm(
                context.from_numpy(m2),
                transA=False,
                transB=False,
                affinity=f"::gemm_optimized__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = m1 @ m2

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_matmul_random_rec_NT(context: DaphneContext, seed: int):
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
            m1 = rng.integers(1, 100, size=(40, 50), dtype=np_dtype)
            m2 = rng.integers(1, 100, size=(100, 50), dtype=np_dtype)
        else:
            m1 = rng.random([40, 50], dtype=np_dtype)
            m2 = rng.random([100, 50], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemm(
                context.from_numpy(m2),
                transA=False,
                transB=True,
                affinity=f"::gemm_optimized__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = m1 @ m2.T

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_matmul_random_rec_TN(context: DaphneContext, seed: int):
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
            m1 = rng.integers(1, 100, size=(100, 40), dtype=np_dtype)
            m2 = rng.integers(1, 100, size=(100, 50), dtype=np_dtype)
        else:
            m1 = rng.random([100, 40], dtype=np_dtype)
            m2 = rng.random([100, 50], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemm(
                context.from_numpy(m2),
                transA=True,
                transB=False,
                affinity=f"::gemm_optimized__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = m1.T @ m2

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_matmul_random_rec_TT(context: DaphneContext, seed: int):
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
            m1 = rng.integers(1, 100, size=(50, 40), dtype=np_dtype)
            m2 = rng.integers(1, 100, size=(100, 50), dtype=np_dtype)
        else:
            m1 = rng.random([50, 40], dtype=np_dtype)
            m2 = rng.random([100, 50], dtype=np_dtype)

        res = (
            context.from_numpy(m1)
            .gemm(
                context.from_numpy(m2),
                transA=True,
                transB=True,
                affinity=f"::gemm_optimized__DenseMatrix_{daphne_dtype}",
            )
            .compute()
        )
        np_res = m1.T @ m2.T

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_matmul_NN_1024x1024(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    m1 = rng.random([1024, 1024], dtype=np.float32)
    m2 = rng.random([1024, 1024], dtype=np.float32)

    res = (
        context.from_numpy(m1)
        .gemm(
            context.from_numpy(m2),
            transA=False,
            transB=False,
            affinity="::gemm_optimized__DenseMatrix_float",
        )
        .compute()
    )
    np_res = m1 @ m2

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_matmul_NT_1024x1024(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    m1 = rng.random([1024, 1024], dtype=np.float32)
    m2 = rng.random([1024, 1024], dtype=np.float32)

    res = (
        context.from_numpy(m1)
        .gemm(
            context.from_numpy(m2),
            transA=False,
            transB=True,
            affinity="::gemm_optimized__DenseMatrix_float",
        )
        .compute()
    )
    np_res = m1 @ m2.T

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_matmul_TN_1024x1024(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    m1 = rng.random([1024, 1024], dtype=np.float32)
    m2 = rng.random([1024, 1024], dtype=np.float32)

    res = (
        context.from_numpy(m1)
        .gemm(
            context.from_numpy(m2),
            transA=True,
            transB=False,
            affinity="::gemm_optimized__DenseMatrix_float",
        )
        .compute()
    )
    np_res = m1.T @ m2

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_matmul_TT_1024x1024(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    m1 = rng.random([1024, 1024], dtype=np.float32)
    m2 = rng.random([1024, 1024], dtype=np.float32)

    res = (
        context.from_numpy(m1)
        .gemm(
            context.from_numpy(m2),
            transA=True,
            transB=True,
            affinity="::gemm_optimized__DenseMatrix_float",
        )
        .compute()
    )
    np_res = m1.T @ m2.T

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_matmul_NN_non_aligned_square(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for n in range(11, 121, 11):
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
            # NN, NT, TN, TT
            for transa, transb in [
                (False, False),
                (False, True),
                (True, False),
                (True, True),
            ]:
                if "int" in daphne_dtype:
                    m1 = rng.integers(1, 100, size=(n, n), dtype=np_dtype)
                    m2 = rng.integers(1, 100, size=(n, n), dtype=np_dtype)
                else:
                    m1 = rng.random([n, n], dtype=np_dtype)
                    m2 = rng.random([n, n], dtype=np_dtype)

                res = (
                    context.from_numpy(m1)
                    .gemm(
                        context.from_numpy(m2),
                        transA=transa,
                        transB=transb,
                        affinity=f"::gemm_optimized__DenseMatrix_{daphne_dtype}",
                    )
                    .compute()
                )

                m1_v = m1.T if transa else m1
                m2_v = m2.T if transb else m2
                np_res = m1_v @ m2_v

                assert isinstance(res, np.ndarray)
                assert res.shape == np_res.shape
                assert np.allclose(res, np_res)
