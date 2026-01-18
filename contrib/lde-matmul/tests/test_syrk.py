from daphne.context.daphne_context import DaphneContext
import numpy as np
from fixtures import context, seed


def test_syrk_identity(context: DaphneContext, seed: int):
    m1 = np.identity(100, dtype=np.float32)

    res = context.from_numpy(m1).syrk("::syrkFloat").compute()
    np_res = m1.T @ m1

    assert isinstance(res, np.ndarray)
    assert res.shape == np_res.shape
    assert np.allclose(res, np_res)


def test_syrk_random(context: DaphneContext, seed: int):
    rng = np.random.default_rng(seed)

    for _ in range(50):
        m1 = rng.random([100, 100], dtype=np.float32)

        res = context.from_numpy(m1).syrk("::syrkFloat").compute()
        np_res = m1.T @ m1

        assert isinstance(res, np.ndarray)
        assert res.shape == np_res.shape
        assert np.allclose(res, np_res)
