import pytest
from daphne.context.daphne_context import DaphneContext


@pytest.fixture
def context() -> DaphneContext:
    return DaphneContext()


@pytest.fixture
def seed() -> int:
    """fixed seed for numpy prng"""
    return 4  # chosen by fair dice roll, guaranteed to be random
