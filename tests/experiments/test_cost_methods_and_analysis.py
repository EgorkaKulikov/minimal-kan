"""Tests of protocol T-ML-12c-p2 code (critic fixes B1-B3, M1-M6, m1-m2)."""
import json
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(__file__)
EXP = os.path.join(HERE, "..", "..", "experiments", "paper-ml", "T-ML-12c")
sys.path.insert(0, EXP)

import compute12c as CC  # noqa: E402
import analyse12c as AN  # noqa: E402
import plan12c as PL  # noqa: E402
from minimal_kan.bench.grant_bench.local_fused import local_fused  # noqa: E402
from minimal_kan.bench.grant_bench.sparse_bspline import SparseBSplineLayer  # noqa: E402

DT = torch.float64


def test_inference_path_skips_derivatives():
    calls = []
    lay = SparseBSplineLayer(2, 3, 11, 3)

    def ev(x, need_d=True):
        calls.append(need_d)
        return lay._eval(x, need_d)

    x = 2 * torch.rand(50, 2, dtype=DT) - 1
    with torch.no_grad():
        y0 = local_fused(x, lay.coef, ev)
    assert calls == [False]
    calls.clear()
    y1 = local_fused(x, lay.coef, ev)               # coef requires grad, x does not
    assert calls == [False]
    assert torch.allclose(y0, y1, atol=0, rtol=0)
    calls.clear()
    xg = x.clone().requires_grad_(True)
    local_fused(xg, lay.coef, ev).sum().backward()
    assert calls == [True] and xg.grad is not None


def test_cheb_vec_equals_loop():
    from minimal_kan.bench.grant_bench import edges_own as eo
    torch.manual_seed(0)
    for deg in (1, 7, 63):
        a = eo.ChebLayer(2, 1, deg, 1.0, True, 1.0)
        b = CC.ChebVecLayer(2, 1, deg)
        x = 2 * torch.rand(300, 2, dtype=DT) - 1
        assert torch.max(torch.abs(a.feats(x) - b.feats(x))).item() <= 1e-12


def test_parse_and_modal_family():
    assert CC.parse_chosen("ms[family=EP,l1=-1,l2=-3][-1,1]") == ("EP", {"l1": -1.0, "l2": -3.0})
    ch = [["ms[family=T,gamma=3.1][-1,1]"], ["ms[family=ET,mu=1,gamma=3][-1,1]"],
          ["ms[family=T,gamma=2.9][-1,1]"]]
    assert CC.modal_family(ch) == ("T", {"gamma": 3.1})
    two = [["ms[family=B][-1,1]", "ms[family=ET,mu=1,gamma=3][-1,1]"]]
    assert CC.modal_family(two)[0] == "ET"          # d_in = 2: worst cost class of the coordinates


@pytest.mark.parametrize("prec", [torch.float64, torch.float32])
@pytest.mark.parametrize("d_in", [1, 2])
def test_make_every_method(prec, d_in):
    x = (2 * torch.rand(64, d_in, dtype=prec) - 1)
    for m in CC.TIMED:
        for fam in (["T", "EP", "ET", "B", "H"] if m.startswith("phi_hat") else [None]):
            if m == "phi_hat_lib" and prec == torch.float32:
                continue                                 # library layer is float64 only
            lay = CC.make(m, 24, d_in, prec, fam)
            y = lay(x if m != "phi_hat_lib" else x.to(DT))
            assert y.shape == (64, 1) and torch.isfinite(y).all()


def test_ops_and_memory_independent_of_K_for_local():
    for m in ("phi_hat", "bspl2_s", "bspl3_s"):
        assert CC.ops_per_input(m, 16) == CC.ops_per_input(m, 1536)
        assert CC.memory_per_input(m, 16, 8) == CC.memory_per_input(m, 1536, 8)
    for m in ("cheb_loop", "cheb_vec", "fourier", "rbf", "bspl3_effkan"):
        assert CC.ops_per_input(m, 1536)["arith"] > 10 * CC.ops_per_input(m, 16)["arith"]


def test_thresholds_table():
    assert AN.threshold(12, 0.05) == 10 and AN.threshold(12, 0.025) == 11
    assert AN.threshold(7, 0.05) == 7 and AN.threshold(7, 0.025) == 7
    assert AN.threshold(6, 0.025) is None           # n <= 6: first Holm step unreachable
    assert abs(AN.binom_two_sided(10, 12) - 0.0386) < 1e-3


def _cells(spec):
    out = {}
    for (t, m, eps), node in spec.items():
        if node is not None:
            out[(t, m, eps)] = {"target": t, "method": m, "eps": eps, "node": node, "dim": 1}
    return out


def test_analyse_rival_exclusion_and_cheb_min():
    from plan12c import k_per_edge
    eps = 1e-5
    spec, times = {}, {}
    for i in range(9):
        t = f"c_x{i}"
        spec[(t, "phi_hat", eps)] = 96
        spec[(t, "cheb", eps)] = 48
        spec[(t, "fourier", eps)] = 64 if i < 8 else None
        spec[(t, "rbf", eps)] = None
    spec[("c_none", "phi_hat", eps)] = 96            # no global base reached -> excluded
    spec[("c_phi_fail", "cheb", eps)] = 48           # phi did not reach -> excluded
    Kp, Kc, Kf = k_per_edge("phi_hat", 96, 1), k_per_edge("cheb", 48, 1), k_per_edge("fourier", 64, 1)
    times[("phi_hat", "T", Kp, 1)] = (1e-3, 2e-3)
    times[("cheb_loop", None, Kc, 1)] = (9e-3, 9e-3)
    times[("cheb_vec", None, Kc, 1)] = (5e-3, 4e-3)  # cheaper implementation is used
    times[("fourier", None, Kf, 1)] = (6e-3, 6e-3)
    rows = AN.analyse(times, _cells(spec), {}, eps, 1)
    by = {r["target"]: r for r in rows}
    assert "excluded" in by["c_none"]["note"] and "excluded" in by["c_phi_fail"]["note"]
    assert by["c_x0"]["rival"] == "cheb" and abs(by["c_x0"]["r"] - 2.0) < 1e-12
    v = AN.verdict(rows, 0.05)
    assert v["n"] == 9 and v["plus"] == 9 and v["outcome"] == "win"
    v6 = AN.verdict(rows[:6], 0.05)
    assert v6["outcome"] == "not testable (n < 7)"


def test_plan_cells_prefix_and_dim(tmp_path, monkeypatch):
    res = {"cells": {
        "cond2_nz|a1|phi_hat|1e-05": {"median": 100.0, "node": 128},
        "cond2|a1|phi_hat|1e-05": {"median": 100.0, "node": 128},        # wrong prefix, ignored
        "cond2_nz|s1|cheb|0.001": {"median": 30.0, "node": 32},
        "cond2_nz|c_hk_mid|rbf|1e-05": {"median": math.inf, "node": None}}}
    (tmp_path / "pilot-analysis.json").write_text(json.dumps(res))
    monkeypatch.setattr(PL, "L_DIR", str(tmp_path))
    cs = PL.cells(True)
    keys = {(c["target"], c["method"]) for c in cs}
    assert keys == {("a1", "phi_hat"), ("s1", "cheb")}
    assert all(c["dim"] == 2 for c in cs)             # a1 and s1 are 2-D (targets12), not by prefix


def test_sign_ci_contains_median():
    rs = [0.5, 0.9, 1.1, 1.2, 1.3, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    lo, hi = AN.sign_ci(rs)
    assert lo <= AN.median(rs) <= hi


def test_time_block_interleaves_all_methods():
    import time12c as TM
    x = 2 * torch.rand(256, 1, dtype=DT) - 1
    layers = {f"{m}|": CC.make(m, 16, 1, DT, "T" if m.startswith("phi_hat") else None)
              for m in ("phi_hat", "cheb_vec", "fourier")}
    res = TM.time_block(layers, x, reps=4, seed=1, t0=0.0)
    assert set(res) == set(layers)
    for v in res.values():
        assert all(len(v[k]) == 4 for k in ("fwd", "fb", "fwd_cpu", "fb_cpu"))


def test_quiet_rule_uses_margin_over_threads(monkeypatch):
    import time12c as TM
    monkeypatch.setattr(TM.os, "getloadavg", lambda: (5.2, 5.0, 4.0))
    assert TM.quiet(4)[0] is True and TM.quiet(1)[0] is False
