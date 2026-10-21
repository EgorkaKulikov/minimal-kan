"""Tests of the T-ML-12L-p1 addendum (error away from the singularity): region12 and the opt-in flag."""
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from grant_bench import modeL12 as ML, region12 as RG, targets12 as T  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCR = os.path.join(ROOT, "experiments", "grant_kan", "T-ML-12", "scripts")


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_rg", os.path.join(SCR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_singularity_of_targets():
    sing = {n: RG.singularity(T.get(n)) for n in T.r9_names()}
    with_s = sorted(n for n, s in sing.items() if s)
    exp = sorted([f"c_{a}{b}_{lv}" for a in "hd" for b in "kp" for lv in ("low", "mid", "high")] + ["a2", "a3"])
    assert with_s == exp
    for n in with_s:
        coord, c, kind = sing[n]
        assert coord == 0
        assert (kind, c) in (("kink", 0.3), ("peak", 0.2))
    for n in ("g_mid", "p3", "e1", "a1"):
        assert sing[n] is None


def test_kink_location_matches_target():
    # the kink of c_hk_mid is where the one-sided slopes of f differ (|x - 0.3| term)
    t = T.get("c_hk_mid")
    h = 1e-6
    def jump(x):
        X = np.array([[x - 2 * h], [x - h], [x], [x + h], [x + 2 * h]])
        v = t(X)
        return abs((v[4] - v[3]) / h - (v[1] - v[0]) / h)
    assert jump(0.3) > 100 * jump(0.1)


def test_away_errors_on_fake_data():
    X = np.linspace(-1, 1, 2001)[:, None]
    y = np.zeros(2001)
    pred = np.where(np.abs(X[:, 0] - 0.3) <= 0.07, 1.0, 1e-6)    # large error only near the singularity
    e = RG.away_errors(pred, y, X, 0, 0.3)
    assert set(e) == {"0.05", "0.1", "0.2"}
    assert abs(e["0.1"]["rmse"] - 1e-6) < 1e-15 and abs(e["0.1"]["max"] - 1e-6) < 1e-15
    assert e["0.05"]["max"] == 1.0                             # 0.05 < 0.07: the bad strip is partly included
    assert e["0.2"]["n"] == int(np.sum(np.abs(X[:, 0] - 0.3) > 0.2))


def test_final_rows_unchanged_without_flag_and_extended_with_it():
    sel = ML.select("B", "c_hk_low", 16)
    a = ML.final("c_hk_low", 16, sel, seeds=(1,))
    b = ML.final("c_hk_low", 16, sel, seeds=(1,), extra=RG.extra_for(T.get("c_hk_low")))
    assert "away" not in a[0]
    assert {k: v for k, v in b[0].items() if k not in ("away", "sing", "t_fit")} == \
           {k: v for k, v in a[0].items() if k != "t_fit"}
    assert b[0]["sing"] == {"coord": 0, "centre": 0.3, "kind": "kink"}
    assert b[0]["away"]["0.1"]["rmse"] <= b[0]["max"] + 1e-15
    assert RG.extra_for(T.get("g_mid")) is None


def test_driver_flag(tmp_path, monkeypatch):
    RUN = _load("run_tml12")
    calls = []

    def fake_final(name, P, sel, seeds=ML.FINAL_SEEDS, extra=None):
        calls.append(extra is not None)
        return [{"seed": 1, "status": "ok", "rmse": 1.0, "max": 1.0}]

    monkeypatch.setattr(RUN.ML, "select", lambda m, n, P: {"K": 8, "chosen": [], "chosen_desc": [],
                        "val": 1.0, "K_eff": 1, "n_admissible": 1, "n_solves": 3, "t_select": 0.0, "log": []})
    monkeypatch.setattr(RUN.ML, "final", fake_final)
    monkeypatch.setattr(RUN.ML, "p_grid", lambda d: [8])
    out1, out2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    RUN.task(("c_hk_low", "B", str(out1), 0, []))             # pilot-style job tuple (no flag)
    RUN.task(("c_hk_low", "B", str(out2), 0, [], True))       # full run with --region-errors
    assert calls == [False, True]
    r1 = json.loads(open(out1).read().splitlines()[0])
    r2 = json.loads(open(out2).read().splitlines()[0])
    assert "region_addendum" not in r1 and r2["region_addendum"] == "T-ML-12L-p1"


def _rows(vals):
    """vals: {(target, method): E_away(0.1) for 10 seeds}"""
    out = []
    for (t, m), v in vals.items():
        fin = [{"seed": s, "status": "ok", "rmse": v, "max": v,
                "away": {d: {"rmse": v, "max": v, "n": 100} for d in ("0.05", "0.1", "0.2")}}
               for s in range(1, 11)]
        out.append({"target": t, "method": m, "P_budget": 1536, "status": "ok", "final": fin,
                    "region_addendum": "T-ML-12L-p1"})
    return out


def test_analyse_region12_fake():
    AN = _load("analyse_region12")
    ts = [f"c_hk_{i}" for i in range(12)]
    vals = {}
    for i, t in enumerate(ts):
        vals[(t, "phi_hat")] = 1e-6
        vals[(t, "bspl3")] = 5e-7                                 # local base better: descriptive only
        vals[(t, "cheb")] = 1e-4 if i < 11 else 1e-7               # 11 wins, 1 loss
        vals[(t, "fourier")] = 1e-3
    cells = AN.hl_cells(_rows(vals))
    assert all(c["status"] == "ok" for c in cells.values())
    assert cells["c_hk_0"]["rival"] == "cheb"
    o = AN.outcome(cells)
    assert (o["pos"], o["neg"]) == (11, 1) and o["outcome"] == "win"
    d = AN.descriptive_local(_rows(vals))
    assert abs(d["bspl3"]["median_ci"][0] - 0.5) < 1e-12           # B3/phi = 0.5, reported, no test
    # too few cells -> not testable
    small = {k: v for k, v in vals.items() if k[0] in ts[:5]}
    assert AN.outcome(AN.hl_cells(_rows(small)))["outcome"] == "not testable"
