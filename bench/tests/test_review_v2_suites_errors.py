"""CL-4: exceptions in the shape search are recorded (not silently turned into a bad candidate); cond guards
catch only linear-algebra failures."""
import math
import warnings

import numpy as np
import pytest
import torch

from minimal_kan_bench.common import shape_search as SS
from minimal_kan_bench.suites.approx_e import _fit as F

GRID = (np.geomspace(0.5, 50, 9),)


def _feasible(fam, th):
    return True


def _loss(th):
    if th[0] > 10:
        raise ValueError("model blew up")
    return float((np.log(th[0]) - np.log(3.0)) ** 2)


def test_search_records_dropped_candidates():
    dropped = []
    with pytest.warns(RuntimeWarning, match="dropped because the loss raised"):
        th, v, _ = SS.search(_loss, "TE", GRID, _feasible, dropped=dropped)
    assert abs(th[0] - 3.0) < 1e-3
    assert dropped and all("ValueError: model blew up" in e for _, e in dropped)


def test_search_without_errors_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SS.search(lambda th: float((th[0] - 2.0) ** 2), "TE", GRID, _feasible)


def test_all_candidates_failing_names_the_error():
    def bad(th):
        raise KeyError("x")
    with pytest.raises(RuntimeError, match="KeyError"):
        SS.search(bad, "TE", GRID, _feasible)


def test_quality_records_the_error():
    q = SS.quality(lambda th: (_ for _ in ()).throw(ValueError("no")), 1.0, [1.0])
    assert q["crit_true"] == math.inf and "ValueError" in q["crit_true_error"]


def test_programming_error_in_design_is_not_swallowed():
    def design(t):
        raise TypeError("bug in the design")
    with pytest.raises(TypeError):
        F.fit_design(design, lambda t: t)


def test_fit_design_ok():
    r = F.fit_design(lambda t: torch.stack([torch.ones_like(t), t], -1), lambda t: 2 * t + 1, n_fit=11, n_eval=13)
    assert r["rmse_test"] < 1e-12 and math.isfinite(r["cond"])
