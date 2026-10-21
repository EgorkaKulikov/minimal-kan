"""Tests of the T-ML-10 bench: grids, parameter counts, matching, stats, targets."""
import math

import pytest
import torch

from grant_bench import budget, methods, stats, targets10, train

torch.set_default_dtype(torch.float64)
ARCHS = [[1, 1], [2, 1], [2, 5, 1]]


def test_grids_have_k16():
    g = methods.grids()
    assert set(g) == set(methods.METHODS)
    assert all(len(v) == 16 for v in g.values())


@pytest.mark.parametrize("method", methods.METHODS)
@pytest.mark.parametrize("widths", ARCHS)
def test_count_matches_model(method, widths):
    """Analytic count == trainable parameters of the built model, every config."""
    for cfg in methods.grids()[method]:
        size = 4 if method != "mlp" else 3
        if method == "phi_hat" and methods.lam_abs(cfg) * 2 / size > 2:
            size = 6
        torch.manual_seed(0)
        model = methods.build(method, cfg, widths, size)
        assert methods.n_trainable(model) == budget.count(method, cfg, widths, size), cfg


@pytest.mark.parametrize("method", methods.METHODS)
def test_forward_shape_and_float64(method):
    cfg = methods.grids()[method][0]
    model = methods.build(method, cfg, [2, 5, 1], 5)
    y = model(2 * torch.rand(7, 2) - 1)
    assert y.shape == (7, 1) and y.dtype == torch.float64


def test_match_params_tolerance():
    for method, lst in methods.grids().items():
        for cfg in lst:
            for w in ARCHS:
                for P in targets10.P_GRID[str(w)]:
                    m = budget.match_params(method, cfg, w, P)
                    if m is not None:
                        assert abs(m[1] - P) <= 0.05 * P + 1e-9


def test_protocol_feasibility_table_phi():
    """T-ML-10-p2 table: phi-hat/B [2,5,1] infeasible at P = 25, 50; 105 at P = 100."""
    cfg = {"family": "B"}
    w = [2, 5, 1]
    assert budget.match_params("phi_hat", cfg, w, 25) is None
    assert budget.match_params("phi_hat", cfg, w, 50) is None
    assert budget.match_params("phi_hat", cfg, w, 100) == (5, 105)
    assert budget.match_params("phi_hat", cfg, [1, 1], 100) == (98, 100)


def test_targets_normalised_and_cells():
    assert len(targets10.cells()) == 72
    for name in targets10.RAW:
        d = targets10.dim(name)
        g = torch.linspace(-1, 1, 401)
        x = g[:, None] if d == 1 else torch.cartesian_prod(g, g)
        assert abs(float(targets10.target(name, x).abs().max()) - 1) < 1e-3


def test_sign_test_and_holm():
    assert stats.sign_test([2.0] * 6)[2] == pytest.approx(2 / 64)
    assert stats.sign_test([2.0, 0.5])[2] == 1.0
    assert stats.holm([0.001, 0.04, 0.03]) == [True, False, False]


def test_median_ci_needs_six():
    assert stats.median_ci_sign([1.0] * 5) is None
    med, lo, hi = stats.median_ci_sign([0.9, 1.0, 1.1, 1.2, 0.95, 1.05])
    assert lo == 0.9 and hi == 1.2 and med == pytest.approx(1.025)


def test_run_job_smoke():
    job = {"method": "cheb", "cfg": methods.grids()["cheb"][0], "target": "a1",
           "P": 25, "seed": 101, "epochs": [5, 10], "lr": 1e-2, "phase": "select"}
    rec = train.run_job(job)
    assert rec["status"] == "ok" and rec["P_model"] == rec["P_act"]
    assert math.isfinite(rec["rmse_val_10"])
