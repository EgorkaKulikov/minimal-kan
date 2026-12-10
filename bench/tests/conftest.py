"""Shared pytest configuration for the bench package tests.

Tests named ``test_resample*`` or ``test_quick_resample*`` recompute cells of a migrated experiment and
compare them with the stored runs. Those runs were produced on the reference platform (macOS arm64,
torch 2.13, see ``requirements-paper.lock.txt``); on another BLAS / torch build the comparison differs at
rounding level, and training trajectories amplify that difference. Such tests are marked
``reference_platform`` automatically: CI deselects them, local runs on the reference platform keep them.
"""
import pytest


def pytest_collection_modifyitems(config, items):
    for item in items:
        name = item.originalname or item.name
        if name.startswith(("test_resample", "test_quick_resample")):
            item.add_marker(pytest.mark.reference_platform)


@pytest.fixture(autouse=True)
def _restore_torch_default_dtype():
    """Experiment jobs set ``torch.set_default_dtype(torch.float64)`` for their process; restore it per test
    so that tests do not depend on the order in which they run."""
    import torch

    prev = torch.get_default_dtype()
    yield
    torch.set_default_dtype(prev)
