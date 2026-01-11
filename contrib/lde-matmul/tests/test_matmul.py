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


def test_matmul_random(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.double)
        m2 = rng.random([100, 100], dtype=np.double)

        res = (
            context.from_numpy(m1)
            .gemm(context.from_numpy(m2), affinity="::generic_mat_mul")
            .compute()
        )
        np_res = m1 @ m2

        print(res, np_res)

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)
