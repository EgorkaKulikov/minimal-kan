"""Tests of the T-ML-10 bench: grids, parameter counts, matching, stats, targets."""
import math

import pytest
import torch

from minimal_kan.bench.grant_bench import budget, methods, stats, targets10, train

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


# ---- r6/r7 amendments: RBF LayerNorm, own-edge init (variant (b)), report point ----

def test_rbf_layernorm_only_above_two_inputs():
    from minimal_kan.bench.grant_bench import edges_own as eo
    cfg = methods.grids()["rbf"][0]
    m = methods.build("rbf", cfg, [2, 5, 1], 6)
    assert m.layers[0].layernorm is None and m.layers[1].layernorm is not None
    assert methods.build("rbf", cfg, [1, 1], 6).layers[0].layernorm is None
    m0 = methods.build("rbf", cfg, [2, 5, 1], 6, rbf_layernorm=False)
    assert all(l.layernorm is None for l in m0.layers)
    with pytest.raises(ValueError):
        eo.RBFLayer(2, 3, 5, layernorm=True)
    # parameter count with and without LayerNorm (affine: 2 x 5 on the second layer)
    assert methods.n_trainable(m) - methods.n_trainable(m0) == 10
    assert budget.count("rbf", cfg, [2, 5, 1], 6) == methods.n_trainable(m)
    assert budget.count("rbf", cfg, [2, 5, 1], 6, layernorm=False) == methods.n_trainable(m0)


def _first_coef(model):
    return model.layers[0].coef.detach().clone()


def test_own_init_is_scalar_rescaling_of_one_draw():
    """Variant (b): the same normal draw for every family, multiplied by one scalar."""
    zs = []
    for cfg in methods.grids()["phi_hat"]:
        torch.manual_seed(7)
        m = methods.build("phi_hat", cfg, [2, 5, 1], 8)
        zs.append(_first_coef(m) / m.init_info["sigma_init"])
    for z in zs[1:]:
        assert torch.allclose(z, zs[0], rtol=1e-12, atol=0)


def test_own_init_equal_edge_rms_across_families():
    """RMS of the initial edge function is equal across families (ratio max/min <= 1.2)."""
    t = torch.linspace(-1, 1, 401)[:, None]
    rms = {}
    for cfg in methods.grids()["phi_hat"]:
        vals = []
        for seed in range(50):
            torch.manual_seed(seed)
            m = methods.build("phi_hat", cfg, [1, 1], 20)
            with torch.no_grad():
                vals.append(float(m(t).pow(2).mean()))
        rms[str(cfg)] = math.sqrt(sum(vals) / len(vals))
    r = max(rms.values()) / min(rms.values())
    assert r <= 1.2, rms


def test_own_sigma_reference_values():
    s, s_phi, s_B = methods.own_sigma("phi_hat", {"family": "B"}, 20)
    assert s == pytest.approx(0.3) and s_phi == pytest.approx(s_B)
    for init in (1.0, 3.0):
        s, _, _ = methods.own_sigma("B", {"delta": 0.0, "base": False, "init": init}, 20)
        assert s == pytest.approx(0.1 * init)


def test_report_point_best_upto():
    job = {"method": "phi_hat", "cfg": {"family": "T", "gamma": 3}, "target": "a1",
           "P": 25, "seed": 101, "epochs": [20, 60], "lr": 5e-2, "phase": "refit"}
    rec = train.run_job(job)
    assert rec["status"] == "ok" and rec["report_point"] == "min_train_loss"
    assert rec["best_epoch_20"] <= 20 and rec["best_epoch_60"] <= 60
    assert rec["rmse_train_60"] <= rec["rmse_train_20"] + 1e-15
    assert rec["rmse_train_60"] <= rec["rmse_train_final"] + 1e-15
    assert "rmse_test_60" in rec and "sigma_init" in rec
