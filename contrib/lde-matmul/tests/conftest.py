import atexit
import shutil
import tempfile

import daphne.utils.consts
import pytest

# DaphneLib writes its script and results to fixed file names in ~/.daphnelib,
# so two test runs at once read each other's results. Give each run its own
# directory. The path is copied by name on import, so this has to happen before
# any test module imports the rest of the library.
daphne.utils.consts.TMP_PATH = tempfile.mkdtemp(prefix="daphnelib-")
atexit.register(shutil.rmtree, daphne.utils.consts.TMP_PATH, ignore_errors=True)


@pytest.fixture(autouse=True)
def _no_vectorized_engine(monkeypatch):
    # DaphneLib passes --vec when VEC_ENABLED is set at all, even to 0. The
    # kernels parallelise internally with OpenMP, so the engine's worker
    # threads each start a full OpenMP team and oversubscribe the cores. It
    # also splits matMul's lhs by rows even when lhs is transposed, which
    # crashes TN and TT.
    monkeypatch.delenv("VEC_ENABLED", raising=False)
