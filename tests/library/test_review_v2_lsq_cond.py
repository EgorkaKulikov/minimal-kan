"""CL-4: a failing cond(A) in lsq_fit_function is recorded (cond_error + warning), other errors propagate."""
import pytest
import torch

import minimal_kan.fit.lsq as L
from minimal_kan.basis import MinimalSplineBasis, Poly

DT = torch.float64


def _basis():
    return MinimalSplineBasis.uniform(6, -1.0, 1.0, Poly())


def test_cond_ok_has_no_error():
    r = L.lsq_fit_function(_basis(), torch.sin, n_fit=101, n_eval=203)
    assert r.cond_error is None and r.cond < 1e3


def test_cond_failure_is_recorded(monkeypatch):
    def bad(A):
        raise torch.linalg.LinAlgError("svd did not converge")
    monkeypatch.setattr(L.torch.linalg, "cond", bad)
    with pytest.warns(RuntimeWarning, match="cond"):
        r = L.lsq_fit_function(_basis(), torch.sin, n_fit=101, n_eval=203)
    assert r.cond == float("inf") and "LinAlgError" in r.cond_error
    assert r.rmse < 1e-2                                      # the fit itself is kept


def test_unexpected_error_propagates(monkeypatch):
    def bad(A):
        raise KeyboardInterrupt
    monkeypatch.setattr(L.torch.linalg, "cond", bad)
    with pytest.raises(KeyboardInterrupt):
        L.lsq_fit_function(_basis(), torch.sin, n_fit=101, n_eval=203)
