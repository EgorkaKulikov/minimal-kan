# -*- coding: utf-8 -*-
"""Tests of the T-ML-3 r6 setup (experiments/paper-ml/T-ML-3/tml3_p6.py), stream S-3.

Protocol r6 (author's working protocol T-ML-3-p6, not published): random init N(0, 0.3^2)
for every coefficient of both layers, no projection through the basis (rule 13); second
layer always B on [-3, 3]; reported point = minimal training RMSE (Adam + LBFGS);
E_floor with scales {0.5, 1, 1.5}.
"""
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TML3 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "experiments", "paper-ml", "T-ML-3")
if TML3 not in sys.path:
    sys.path.insert(0, TML3)

import tml3_p6 as P  # noqa: E402
import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402


def test_init_same_law_and_bitwise_equal_across_families():
    """Rule 13: the first-layer coefficients do not depend on the family (same shape)."""
    coefs = {}
    for v in ("B", "T", "H", "EP", "ET"):
        m = P.TwoLayerKAN(v, 2)
        m.init_random(7)
        coefs[v] = [lay.coef.detach().clone() for lay in m.layers]
    for v in ("T", "H", "EP", "ET"):
        for a, b in zip(coefs["B"], coefs[v]):
            assert torch.equal(a, b)
    std = float(coefs["B"][0].std())
    assert 0.2 < std < 0.4


def test_second_layer_is_B_on_domain():
    m = P.TwoLayerKAN("ET", 5, dom=3.0)
    cfg = m.layers[1].cfg
    assert cfg.family == "B" and cfg.n == 20 and cfg.a == -3.0 and cfg.b == 3.0
    assert m.layers[0].coef.shape == (5, 2, 22)


def test_controls_build_and_parameter_counts():
    assert P.TwoLayerKAN("cheb", 2).layers[0].coef.shape[-1] == 22
    assert P.TwoLayerKAN("cubicB", 2).layers[0].coef.shape[-1] == 23   # rule 11: n + 3


def test_train_reports_min_training_point():
    data = H.make_data(T.get_target("sep2d_harm3"), n_train=200, n_test=300)
    m = P.TwoLayerKAN("B", 2)
    r = P.train_p6(m, data, seed=1, epochs=300, lbfgs_iter=20)
    assert r["report_point"] == "min_train_rmse"
    assert r["rmse_train"] <= r["rmse_train_adam_best"] + 1e-15
    assert abs(P._rmse(m, data[0], data[1]) - r["rmse_train"]) <= 1e-14
    assert r["lbfgs_evals"] > 0


def test_floor_exact_when_family_contains_components():
    r = P.floor_rmse("sep2d_harm3", "T")
    assert r["E_floor_221"] < 1e-12
    r = P.floor_rmse("sep2d_et", "ET")
    assert r["E_floor_221"] < 1e-12
    for row in r["scales"]:
        if row["valid"]:
            assert row["max_hidden"] <= 3.0


def test_pi_init_and_clip_reported():
    r = P.one_start("sep2d_harm3", "T", 2, 3, 50, 0, {"n1": 20, "n2": 20, "domain2": 3.0})
    assert "pi_init" in r and "clip_train_init" in r and "learned" in r
    assert 0.0 <= r["clip_train"] <= 1.0


def test_plan_sizes():
    args = {"n1": 20, "n2": 20, "domain2": 3.0}
    assert len(P.plan("pilot", 1, False, P.PILOT_TARGETS, args)) == 84
    assert len(P.plan("full", 1, False, tuple(P.R3.TARGETS), args)) == 840
    assert len(P.plan("full", 1, True, tuple(P.R3.TARGETS), args)) == 168
    j = P.plan("pilot", 2, False, ("comp2d_harm",), args)[0]
    assert j["starts"] == [j["seed"], j["seed"] + 100, j["seed"] + 200]
    assert all(x["w"] == 5 for x in P.plan("pilot", 3, False, ("comp2d_harm",), args))


# ---------------------------------------------------------------------------
# --init random-scaled (variant (b), author decision 2026-10-21; rule-conflicts 2026-10-21)
# ---------------------------------------------------------------------------

def test_random_mode_unchanged_bitwise():
    """'random' reproduces the r6 law N(0, 0.3^2) bitwise (the variant-(a) control stays valid)."""
    for v in H.VARIANTS:
        m = P.TwoLayerKAN(v, 2)
        m.init_random(7, mode="random")
        g = torch.Generator().manual_seed(7)
        ref = P.TwoLayerKAN(v, 2)
        with torch.no_grad():
            for lay in ref.layers:
                lay.coef.normal_(0.0, 0.3, generator=g)
        for a, b in zip(m.layers, ref.layers):
            assert torch.equal(a.coef, b.coef), v


def test_scaled_only_by_a_scalar():
    """Coefficients = (the same normalised draws xi) * sigma_phi: a scalar per family, no fit."""
    for v in H.VARIANTS:
        m = P.TwoLayerKAN(v, 2)
        m.init_random(11, mode="random-scaled")
        g = torch.Generator().manual_seed(11)
        sig = (P.first_layer_sigma(v, 20), P.SIGMA_C)
        for k, lay in enumerate(m.layers):
            xi = torch.empty_like(lay.coef).normal_(0.0, 1.0, generator=g)
            assert torch.equal(lay.coef, xi * sig[k]), (v, k)
    assert P.first_layer_sigma("B", 20) == pytest.approx(P.SIGMA_C, rel=0, abs=1e-15)


def test_scaled_init_equalises_rms_of_edge_functions():
    """RMS of the initial first-layer edge functions over 200 seeds: max/min <= 1.2."""
    rms = {}
    for v in H.VARIANTS:
        m = P.TwoLayerKAN(v, 2)
        vals = []
        for s in range(1, 201):
            m.init_random(s, mode="random-scaled")
            vals.append(P.init_rms(m) ** 2)
        rms[v] = math.sqrt(sum(vals) / len(vals))
    assert max(rms.values()) / min(rms.values()) <= 1.2, rms


def test_lbfgs_runs_more_than_one_iteration_on_unlearned_net():
    """LBFGS-fix: from a stationary Adam state of an unlearned net LBFGS must not stop
    after its first evaluation (formerly g.d ~ -1e-18 > -tolerance_change = -1e-16)."""
    data = H.make_data(T.get_target("sep2d_harm3"), n_train=200, n_test=300)
    m = P.TwoLayerKAN("T", 2)
    r = P.train_p6(m, data, seed=1, epochs=2000, lbfgs_iter=30, init_mode="random-scaled")
    assert r["rmse_train"] > 1e-3          # the net is not learned
    assert r["lbfgs_iters"] > 1
    assert r["lbfgs_evals"] > 1
    assert r["rmse_train"] <= r["rmse_train_adam_best"] + 1e-15



def test_lbfgs_does_not_stop_at_small_gradient():
    """LBFGS-fix, discriminating: at a state with |g|^2 ~ 3e-18 (as at the end of the
    20000-epoch Adam phase of the 18 unlearned L1 runs) the old absolute tolerances
    (1e-14 / 1e-16) stopped LBFGS after one evaluation; make_lbfgs must not."""
    data = H.make_data(T.get_target("sep2d_harm3"), n_train=200, n_test=300)
    x, y = data[0], data[1] * 1e-8
    m = P.TwoLayerKAN("T", 2)
    m.init_random(1, mode="random-scaled")
    with torch.no_grad():
        m.layers[1].coef.mul_(1e-8)
    st = {k: v.detach().clone() for k, v in m.state_dict().items()}

    def run(lb):
        n = [0]

        def cl():
            lb.zero_grad()
            l = P._mse(m, x, y)
            n[0] += 1
            l.backward()
            return l
        lb.step(cl)
        return n[0]
    old = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=50, history_size=50,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)
    assert run(old) == 1                    # the defect, reproduced
    m.load_state_dict(st)
    l0 = float(P._mse(m, x, y))
    assert run(P.make_lbfgs(m.parameters(), 50)) > 1
    assert float(P._mse(m, x, y)) < l0
