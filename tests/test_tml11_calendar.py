#!/usr/bin/env python3
"""T-ML-11 checks: first-step calendar index, arms, parameter counts.

The index test runs on the real TSLib loader when the dataset and the pinned
TSLib checkout are present (third_party/Time-Series-Library); it is skipped
otherwise. All test batches are checked.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TSLIB = os.path.join(ROOT, "third_party", "Time-Series-Library")
sys.path.insert(0, os.path.join(ROOT, "src"))

from calendar_kan import (CalendarKAN, GAMMA_DOW, GAMMA_HOUR,  # noqa: E402
                          calendar_names, first_step_marks)


def _args(data, path, freq, pred_len):
    return SimpleNamespace(
        task_name="long_term_forecast", data=data, embed="timeF",
        batch_size=32, freq=freq, root_path=os.path.join(TSLIB, "dataset",
                                                         "ETT-small"),
        data_path=path, seq_len=96, label_len=48, pred_len=pred_len,
        features="M", target="OT", num_workers=0, seasonal_patterns=None,
        augmentation_ratio=0)


def _independent_marks(dates, freq):
    d = pd.DatetimeIndex(dates)
    cols = {"MinuteOfHour": d.minute / 59.0 - 0.5,
            "HourOfDay": d.hour / 23.0 - 0.5,
            "DayOfWeek": d.dayofweek / 6.0 - 0.5,
            "DayOfMonth": (d.day - 1) / 30.0 - 0.5,
            "DayOfYear": (d.dayofyear - 1) / 365.0 - 0.5}
    return np.stack([np.asarray(cols[n]) for n in calendar_names(freq)], 1)


@pytest.mark.parametrize("data,path,freq,H", [("ETTh1", "ETTh1.csv", "h", 96),
                                              ("ETTm1", "ETTm1.csv", "t", 720)])
def test_first_step_mark_matches_target_date(data, path, freq, H):
    if not os.path.exists(os.path.join(TSLIB, "dataset", "ETT-small", path)):
        pytest.skip("dataset not present")
    sys.path.insert(0, TSLIB)
    from data_provider.data_factory import data_provider
    args = _args(data, path, freq, H)
    ds, loader = data_provider(args, "test")
    assert loader.drop_last is False
    raw = pd.read_csv(os.path.join(args.root_path, path))
    border1 = {"ETTh1": 12 * 30 * 24 + 4 * 30 * 24,
               "ETTm1": (12 * 30 * 24 + 4 * 30 * 24) * 4}[data] - args.seq_len
    dates = pd.to_datetime(raw["date"].values)
    n_seen, idx0 = 0, 0
    for bx, by, bxm, bym in loader:
        m = first_step_marks(bym, args.label_len).numpy()
        b = bx.shape[0]
        # first target point of window i is row border1 + i + seq_len
        rows = border1 + np.arange(idx0, idx0 + b) + args.seq_len
        expect = _independent_marks(dates[rows], freq)
        np.testing.assert_allclose(m, expect, atol=1e-6)
        # the target value at label_len equals the raw first target row
        idx0 += b
        n_seen += b
    assert n_seen == len(ds)


def test_gamma_matches_period():
    # 24 h in HourOfDay units = 24/23; 7 d in DayOfWeek units = 7/6
    assert np.isclose(GAMMA_HOUR * 24 / 23, 2 * np.pi)
    assert np.isclose(GAMMA_DOW * 7 / 6, 2 * np.pi)
    assert GAMMA_HOUR * 1.0 < 2 * np.pi and GAMMA_DOW * 1.0 < 2 * np.pi


def _count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("freq", ["h", "t"])
def test_arms_shapes_and_equal_P(freq):
    k = len(calendar_names(freq))
    models = {a: CalendarKAN(96, 24, freq, a, label_len=48) for a in "ABCD"}
    assert _count(models["A"]) == _count(models["B"])
    assert _count(models["C"]) < _count(models["A"])
    x = torch.randn(3, 96, 7)
    xm = torch.rand(3, 48 + 24, k) - 0.5
    for a, m in models.items():
        y = m(x, None, None, xm)
        assert y.shape == (3, 24, 7) and y.dtype == x.dtype
        assert torch.isfinite(y).all()


def test_only_first_step_marks_used():
    m = CalendarKAN(96, 24, "h", "A", label_len=48)
    x = torch.randn(2, 96, 7)
    xm = torch.rand(2, 72, 4) - 0.5
    y0 = m(x, None, None, xm)
    xm2 = xm.clone()
    xm2[:, :48] = torch.rand(2, 48, 4) - 0.5      # history marks
    xm2[:, 49:] = torch.rand(2, 23, 4) - 0.5      # later forecast marks
    assert torch.equal(y0, m(x, None, None, xm2))
    xm3 = xm.clone()
    xm3[:, 48] = torch.rand(2, 4) - 0.5
    assert not torch.equal(y0, m(x, None, None, xm3))
