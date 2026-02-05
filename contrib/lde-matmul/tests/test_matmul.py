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


def test_matmul_float32_all_trans(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    # NN, NT, TN, TT
    for  (
        transa, 
        transb
    ) in [ 
        (False, False),
        (False, True),
        (True, False),
        (True, True)
    ]: 
        for _ in range(10):
            m1 = rng.random([100, 100], dtype=np.float32)
            m2 = rng.random([100, 100], dtype=np.float32)

            res = (
                context.from_numpy(m1)
                .gemm(context.from_numpy(m2), transA=transa, transB=transb,
                      affinity="::gemm_optimized__DenseMatrix_float")
                .compute()
            )

            m1_v = m1.T if transa else m1
            m2_v = m2.T if transb else m2
            np_res = m1_v @ m2_v

            assert isinstance(res, np.ndarray)
            assert res.shape == np_res.shape
            assert np.allclose(res, np_res)

def test_matmul_float32(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.float32)
        m2 = rng.random([100, 100], dtype=np.float32)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::gemm_optimized__DenseMatrix_float")
            .compute()
        )
        np_res = m1 @ m2

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.float32)
        m2 = rng.random([100, 100], dtype=np.float32)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), transA=False, transB=True,
                  affinity="::gemm_optimized__DenseMatrix_float")
            .compute()
        )
        np_res = m1 @ m2.T

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)


def test_matmul_double(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.float64)
        m2 = rng.random([100, 100], dtype=np.float64)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::gemm_optimized__DenseMatrix_double")
            .compute()
        )
        np_res = m1 @ m2

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.float64)
        m2 = rng.random([100, 100], dtype=np.float64)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), transA=False, transB=True,
                  affinity="::gemm_optimized__DenseMatrix_double")
            .compute()
        )
        np_res = m1 @ m2.T

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)

def test_matmul_random_rec_double(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([50, 100], dtype=np.float64)
        m2 = rng.random([100, 50], dtype=np.float64)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::gemm_optimized__DenseMatrix_double")
            .compute()
        )
        np_res = m1 @ m2

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)

def test_matmul_int32(context: DaphneContext, seed: int): 
    rng = np.random.default_rng(seed)

    for _ in range(50): 
        m1 = rng.integers(low=-10, high=10, size=(100, 100), dtype=np.int32)
        m2 = rng.integers(low=-10, high=10, size=(100, 100), dtype=np.int32)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::gemm_optimized__DenseMatrix_int32_t")
            .compute()
        )
        np_res = np_res = m1 @ m2 

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.array_equal(res, np_res)

def test_matmul_int64(context: DaphneContext, seed: int): 
    rng = np.random.default_rng(seed)

    for _ in range(50): 
        m1 = rng.integers(low=-10, high=10, size=(100, 100), dtype=np.int64)
        m2 = rng.integers(low=-10, high=10, size=(100, 100), dtype=np.int64)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::gemm_optimized__DenseMatrix_int64_t")
            .compute()
        )
        np_res = np_res = m1 @ m2 

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.array_equal(res, np_res)


def test_matmul_uint32(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.integers(low=10, high=100, size=(100, 100), dtype=np.uint32)
        m2 = rng.integers(low=10, high=100, size=(100, 100), dtype=np.uint32)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::gemm_optimized__DenseMatrix_int32_t")
            .compute()
        )
        np_res = np_res = m1 @ m2

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.array_equal(res, np_res)

def test_matmul_uint64(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.integers(low=10, high=1000, size=(100, 100), dtype=np.uint64)
        m2 = rng.integers(low=10, high=1000, size=(100, 100), dtype=np.uint64)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::gemm_optimized__DenseMatrix_uint64_t")
            .compute()
        )
        np_res = np_res = m1 @ m2

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.array_equal(res, np_res)

def test_matmul_float32_transb(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.float32)
        m2 = rng.random([100, 100], dtype=np.float32)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), 
                  transA=False, transB=True, 
                  affinity="::gemm_optimized__DenseMatrix_float")
            .compute()
        )
        np_res = m1 @ m2.T

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)
