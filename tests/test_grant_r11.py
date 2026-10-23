"""Tests of protocol T-ML-12 r11 (plan-critique-protocols-10: NB1, N1(c), NM1-NM4, minors)."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from grant_bench import lattice12 as L, modeL12 as ML, modeL12_cfg as C, peps12 as PE  # noqa: E402
from grant_bench import methods, targets12 as T, budget, targets10  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_chebyshev_whole_grid():                                    # NB1
    assert not hasattr(ML, "cheb_K_max")
    for dim in (1, 2):
        for P in ML.p_grid(dim):
            assert C.K_for_budget("cheb", P, dim) is not None       # every node is computed
    src = open(os.path.join(ROOT, "src", "grant_bench", "modeL12.py")).read()
    assert "isqrt" not in src and "COND_MAX" not in src


def test_cheb_censored_cell_excluded_no_sign():                     # NB1
    phi = [PE.PEps(64.0, 48.0, 64.0, False)] * 10
    cheb = [PE.PEps(math.inf, math.inf, math.inf, True)] * 10
    r = PE.ratio(phi, cheb, 1536, grid=ML.p_grid(1), exclude_censored_base=True)
    assert r.sign == 0 and math.isnan(r.rho) and "NB1" in r.note
    r2 = PE.ratio(phi, cheb, 1536, grid=ML.p_grid(1))               # other bases: M3 table
    assert r2.sign == +1


def test_censored_base_with_fail_excluded():                        # N1(c)
    grid = ML.p_grid(1)
    cv_fail = [(P, None if P == 32 else 1.0) for P in grid]          # failed node, never reached
    cv_ok = [(P, 1.0) for P in grid]
    base_fail = [PE.p_eps(cv_fail, 1e-3)] * 10
    base_cens = [PE.p_eps(cv_ok, 1e-3)] * 10
    phi = [PE.PEps(64.0, 48.0, 64.0, False)] * 10
    assert base_fail[0].censored and base_fail[0].has_fail
    r = PE.ratio(phi, base_fail, 1536, grid=grid)
    assert r.sign == 0 and "N1(c)" in r.note
    assert PE.ratio(phi, base_cens, 1536, grid=grid).sign == +1     # plain censoring: M3


def test_ties_same_grid_interval():                                 # m-b
    grid = ML.p_grid(1)
    phi = [PE.PEps(50.0, 48.0, 64.0, False)] * 10
    base = [PE.PEps(60.0, 48.0, 64.0, False)] * 10
    assert PE.ratio(phi, base, 1536, grid=grid).sign == 0
    base2 = [PE.PEps(80.0, 64.0, 96.0, False)] * 10
    assert PE.ratio(phi, base2, 1536, grid=grid).sign == +1


def test_damped_checked_against_T_lattice():                        # NM1
    lat_T = [c["gamma"] for c in L.phi_lattice() if c["family"] == "T"]
    for n in T.r9_names():
        for comp in T.get(n).sig:
            if comp[0] == "damped":
                assert min(abs(comp[2] - g) / comp[2] for g in lat_T) >= L.MIN_REL_DIST, n
    d, _ = L.phi_hat_distance([("damped", 1.0, 4.3)])               # r10 value: now inside 5 %
    assert d < L.MIN_REL_DIST
    assert [round(T._WD[k], 3) for k in ("low", "mid", "high")] == [3.827, 8.526, 15.4]


def test_lattice_check_file_r11():                                  # NM1: regenerated
    path = os.path.join(ROOT, "experiments", "grant_kan", "T-ML-12", "raw", "r11_lattice_check.json")
    d = json.load(open(path))
    now = {n: dist for n, dist, _, _ in T.check_lattice()}
    assert set(d["targets"]) == set(now)
    for n, v in d["targets"].items():
        assert (math.isinf(v["phi_dist"]) and math.isinf(now[n])) or \
            abs(v["phi_dist"] - now[n]) < 1e-12


def test_e1_mechanical_replacement():                               # NM2
    assert (round(T._r1, 6), round(T._r2, 6)) == (0.95, 3.525)
    assert T.REPLACED["e1"] == ((1.2, 3.3), (0.95, 3.525))
    vals = L.kind_values("exp", -1)
    assert L.gap_midpoint(1.2, vals) == pytest.approx(0.95)
    assert L.gap_midpoint(3.3, vals) == pytest.approx(3.525)
    d, _ = L.phi_hat_distance([("exp", -0.95), ("exp", -3.525)])
    assert d == pytest.approx(0.0526315789, abs=1e-6)


def test_rbf_grid_architecture_dependent():                         # NM3
    for w in ([1, 1], [2, 1], None):
        g = methods.grids(w)["rbf"]
        assert len(g) == 16 and all("ln" not in c for c in g)
        assert {c["base"] for c in g} == {True, False}
        sp = {json.dumps(c, sort_keys=True) for c in g}
        assert len(sp) == 16
    g = methods.grids([2, 5, 1])["rbf"]
    assert len(g) == 16 and {c["ln"] for c in g} == {True, False} and all(c["base"] for c in g)
    # all 16 configurations differ as models on [2, 5, 1] (parameter count or LayerNorm)
    for P in targets10.P_GRID["[2, 5, 1]"]:
        ok = [c for c in g if budget.match_params("rbf", c, [2, 5, 1], P, layernorm=c["ln"])]
        assert len(ok) == 16


def test_one_p_max_for_2d():                                        # NM4
    assert ML.P_MAX == {1: 1536, 2: 3072}
    assert ML.p_grid(1)[-1] == 1536 and ML.p_grid(2)[-1] == 3072
    proto = os.path.join(ROOT, "..", "..", "Scientific Agents", "papers", "grant-kan", "paper-ml",
                         "protocols", "T-ML-12e-p11.md")
    if os.path.exists(proto):
        txt = open(proto).read()
        assert "3072" in txt and "P_max = 1536" not in txt


def test_cheb_stage2_margin_never_narrower():                       # minor
    for a in L.STAGE1_AXIS["cheb"]:
        s2 = C.stage2("cheb", C._axis_cfg("cheb", a))
        assert len(s2) == 6
        assert all(float(c["b"]) >= 1.0 and float(c["a"]) <= -1.0 for c in s2)
        assert len({c["axis"] for c in s2}) == 6


def test_node_at_or_above():                                        # m1
    assert ML.node_at_or_above(50.0, 1) == 64
    assert ML.node_at_or_above(64.0, 1) == 64
    assert ML.node_at_or_above(math.inf, 1) is None
    assert ML.node_at_or_above(100.0, 2) == 128
