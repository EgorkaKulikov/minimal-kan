# -*- coding: utf-8 -*-
"""Tests of the reported point of gk_harness.train_tol (grant-kan, stream S-2).

Supervisor decision (round-log ML wave 1, stream S): the reported state of a run
is the checkpoint with the minimal TRAINING RMSE; "best up to epoch k" for the
slices.  The rule must use no test information and be the same for every variant.
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.join(os.path.dirname(os.path.dirname(HERE)), "experiments", "paper-ml", "common")
if COMMON not in sys.path:
    sys.path.insert(0, COMMON)

import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402


def _data():
    return H.make_data(T.get_target("f_ET"), n_train=200, n_test=300)


@pytest.mark.parametrize("variant", ["B", "ET", "cheb", "cubicB"])
def test_reported_point_is_min_train_checkpoint(variant):
    data = _data()
    m = H.build_model(variant, [1, 1], 10)
    r = H.train_tol(m, data, seed=1, lr=0.2, cap=600, check_every=20, stop_tol=None,
                    slices=(200, 400))
    assert r["report_point"] == "min_train_rmse_checkpoint"
    tr = [c[2] for c in r["curve"]]
    # curve is thinned; the reported value is <= every recorded training value
    assert r["rmse_train"] <= min(tr) + 1e-15
    assert r["rmse_train"] <= r["rmse_train_final"] + 1e-15
    # the model holds the reported state
    assert abs(H._rmse(m, data[0], data[1]) - r["rmse_train"]) <= 1e-14
    assert abs(H._rmse(m, data[2], data[3]) - r["rmse_test"]) <= 1e-14
    assert 0 < r["best_epoch"] <= 600


def test_best_upto_slices_are_monotone_and_bounded():
    data = _data()
    m = H.build_model("ET", [1, 1], 10)
    r = H.train_tol(m, data, seed=2, lr=0.2, cap=600, check_every=20, stop_tol=None,
                    slices=(100, 300))
    bu = r["best_upto"]
    assert set(bu) == {"100", "300", "600"}
    assert bu["100"]["epoch"] <= 100 and bu["300"]["epoch"] <= 300
    assert bu["100"]["rmse_train"] >= bu["300"]["rmse_train"] >= bu["600"]["rmse_train"]
    assert bu["600"]["rmse_train"] == pytest.approx(r["rmse_train"], abs=1e-15)


def test_rule_ignores_test_data():
    """Changing only the test set must not change the reported epoch."""
    x_tr, y_tr, x_te, y_te = _data()
    r1 = H.train_tol(H.build_model("B", [1, 1], 8), (x_tr, y_tr, x_te, y_te), seed=3, lr=0.2,
                     cap=400, check_every=20, stop_tol=None)
    r2 = H.train_tol(H.build_model("B", [1, 1], 8), (x_tr, y_tr, x_te * 0.5, y_te + 1.0), seed=3,
                     lr=0.2, cap=400, check_every=20, stop_tol=None)
    assert r1["best_epoch"] == r2["best_epoch"]
    assert r1["rmse_train"] == r2["rmse_train"]
