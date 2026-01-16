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
