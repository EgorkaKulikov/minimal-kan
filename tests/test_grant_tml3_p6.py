# -*- coding: utf-8 -*-
"""Tests of the T-ML-3 r6 setup (experiments/grant_kan/T-ML-3/tml3_p6.py), stream S-3.

Protocol r6 (papers/grant-kan/paper-ml/protocols/T-ML-3-p6.md): random init N(0, 0.3^2)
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
TML3 = os.path.join(os.path.dirname(HERE), "experiments", "grant_kan", "T-ML-3")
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
