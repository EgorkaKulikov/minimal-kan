"""CL-10: baselines_e run_job restores the torch default dtype and thread count (normal return and error)."""
import pytest
import torch

from minimal_kan_bench.suites.baselines_e import _jobs as J


@pytest.fixture
def float32_default():
    old_d, old_t = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(old_d)
    torch.set_num_threads(old_t)


def test_run_job_restores_dtype_and_threads(float32_default):
    threads = torch.get_num_threads()
    job = dict(part="main", method="mlp", cfg={"depth": 1}, target="a1", P=1, seed=1, epochs=[1], lr=1e-2)
    rec = J.run_job(job, 1, threads=threads - 1 if threads > 1 else 2)
    assert rec["status"] == "infeasible_P"
    assert torch.get_default_dtype() == torch.float32
    assert torch.get_num_threads() == threads


def test_run_job_restores_dtype_on_error(float32_default):
    job = dict(part="main", method="mlp", cfg={}, target="a1", P=1, seed=1, epochs=[1], lr=1e-2)
    with pytest.raises(KeyError):
        J.run_job(job, 1)
    assert torch.get_default_dtype() == torch.float32
