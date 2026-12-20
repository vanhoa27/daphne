import pytest


@pytest.fixture(autouse=True)
def _no_vectorized_engine(monkeypatch):
    # DaphneLib passes --vec when VEC_ENABLED is set at all, even to 0. The
    # kernels parallelise internally with OpenMP, so the engine's worker
    # threads each start a full OpenMP team and oversubscribe the cores. It
    # also splits matMul's lhs by rows even when lhs is transposed, which
    # crashes TN and TT.
    monkeypatch.delenv("VEC_ENABLED", raising=False)
