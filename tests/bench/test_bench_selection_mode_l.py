"""Tests of mode L of T-ML-12 r9: equal 10 + 6 selection scheme (M2), P_eps rule (M4),
censoring table (M3), stop rule, admissibility (P-2, P-3)."""
import math

import numpy as np
import pytest

from minimal_kan.bench.grant_bench import lattice12 as L
from minimal_kan.bench.grant_bench import modeL12 as ML
from minimal_kan.bench.grant_bench import modeL12_cfg as C
from minimal_kan.bench.grant_bench import peps12 as PE

ALL = list(C.METHODS) + list(C.OPTIONAL)


@pytest.mark.parametrize("method", ALL)
def test_equal_scheme_10_plus_6(method):
    s1 = C.stage1(method)
    assert len(s1) == 10
    for w in s1:
        s2 = C.stage2(method, w)
        assert len(s2) == 6


@pytest.mark.parametrize("method", [m for m in ALL if m not in ("phi_hat", "cheb")])
def test_stage2_multiplies_axis_by_mult(method):          # cheb: margin rule r11, test_bench_censoring_and_lattice_check
    for w in C.stage1(method):
        s2 = C.stage2(method, w)
        if w["axis"] == 0.0:                       # zero margin: stage 2 = DELTA2 (as phi_hat B)
            assert tuple(c["axis"] for c in s2) == tuple(L.DELTA2)
            continue
        got = tuple(round(c["axis"] / w["axis"], 12) for c in s2)
        assert got == tuple(L.MULT)
        assert len({c["axis"] for c in s2}) == 6   # six distinct configurations


def test_stage2_phi_hat_multiplies_all_shape_params():
    for w in C.stage1("phi_hat"):
        s2 = C.stage2("phi_hat", w)
        fam = w["lat"]["family"]
        if fam == "B":
            assert tuple(c["delta"] for c in s2) == tuple(L.DELTA2)
            continue
        keys = L._PARAMS[fam]
        for c, m in zip(s2, L.MULT):
            for k in keys:
                assert c["lat"][k] == pytest.approx(w["lat"][k] * m)


def test_stage1_axes_are_the_declared_lattices():
    for m in ("B", "bspl3", "cheb", "fourier", "rbf"):
        assert tuple(c["axis"] for c in C.stage1(m)) == L.STAGE1_AXIS[m]
    assert [c["lat"] for c in C.stage1("phi_hat")] == L.PHI_STAGE1


def test_admissibility_p2_p3():
    et = {"kind": "ms", "a": -1.0, "b": 1.0, "family": "ET", "mu": 0.5, "gamma": 3.0}
    assert C.admissible(et, 66) is False          # gamma (b - a) = 6 >= pi (P-3)
    assert C.admissible(et, 66, p3=False) is True
    t10 = {"kind": "ms", "a": -1.0, "b": 1.0, "family": "T", "gamma": 10.0}
    assert C.admissible(t10, 8) is False          # h = 1/3, |lambda| h = 3.3 > 2 (P-2)
    assert C.admissible(t10, 32) is True


def _c(Ps, Es):
    return list(zip(Ps, Es))


def test_p_eps_needs_three_holding_nodes():
    Ps = [8, 16, 32, 64, 128, 256]
    Es = [1e-1, 1e-6, 1e-2, 1e-4, 1e-6, 1e-7]       # early dip at 16 does not hold
    r = PE.p_eps(_c(Ps, Es), 1e-3)
    assert not r.censored and r.p_high == 64 and r.p_low == 32
    lp = math.log(32) + (math.log(1e-3) - math.log(1e-2)) * (math.log(64) - math.log(32)) / (
        math.log(1e-4) - math.log(1e-2))
    assert r.value == pytest.approx(math.exp(lp))
    assert r.p_low <= r.value <= r.p_high


def test_p_eps_end_of_complete_grid_and_incomplete_tail():
    Ps = [8, 16, 32, 64]
    Es = [1e-1, 1e-1, 1e-1, 1e-6]
    assert PE.p_eps(_c(Ps, Es), 1e-3, complete=True).p_high == 64
    assert PE.p_eps(_c(Ps, Es), 1e-3, complete=False).censored


def test_p_eps_censored_and_none_nodes():
    Ps = [8, 16, 32, 64, 128]
    Es = [1e-1, 1e-4, None, 1e-4, 1e-4]           # a non-counting node breaks the hold
    r = PE.p_eps(_c(Ps, Es), 1e-3)
    assert r.p_high == 64
    assert PE.p_eps(_c(Ps, [1.0] * 5), 1e-3).censored


def _pe(v, lo=None, hi=None):
    if math.isinf(v):
        return PE.PEps(math.inf, math.inf, math.inf, True)
    return PE.PEps(v, lo or v, hi or v, False)


def test_censoring_table():
    pmax = 1536
    phi_c = [_pe(math.inf)] * 10
    phi_ok = [_pe(40, 32, 48)] * 10
    base_c = [_pe(math.inf)] * 10
    base_ok = [_pe(200, 192, 256)] * 10
    r = PE.ratio(phi_c, base_ok, pmax)
    assert r.sign == -1 and r.rho == 0.0              # against phi_hat, rho = 0
    r = PE.ratio(phi_ok, base_c, pmax)
    assert r.sign == +1 and r.rho == pytest.approx(pmax / 40)
    r = PE.ratio(phi_c, base_c, pmax)
    assert r.sign == 0 and math.isnan(r.rho)          # excluded
    r = PE.ratio(phi_ok, base_ok, pmax)
    assert r.sign == +1 and r.rho == pytest.approx(5.0)
    assert r.k_cons == pytest.approx(math.floor(10 * 192 / 48) / 10)   # P_low(base) / P_high(phi)


def test_stop_rule_holds_all():
    ok = [{"status": "ok", "rmse": 1e-6, "cond2": 1e3}] * 10
    bad = ok[:9] + [{"status": "ok", "rmse": 1e-3, "cond2": 1e3}]
    ill = [{"status": "ok", "rmse": 1e-6, "cond2": 1e12}] * 10
    assert ML.holds_all([ok, ok, ok])
    assert not ML.holds_all([ok, ok])
    assert not ML.holds_all([ok, bad, ok])
    assert ML.holds_all([ok, ok, ill])               # stop rule: RMSE only (budget, not P_eps)
    assert ML.counts(ill[0], 1e-5)                   # r10 (N1): cond is printed, not a gate


def test_select_small_integration():
    sel = ML.select("B", "p3", 16)
    assert sel is not None and sel["K"] == 16
    assert 1 <= sel["K_eff"] <= sel["n_admissible"] <= 16
    assert sel["n_solves"] == 3 * sel["n_admissible"]
    fin = ML.final("p3", 16, sel, seeds=(1, 2))
    assert all(r["status"] == "ok" and r["P"] <= 16 for r in fin)


def test_cond_nz_drops_structural_zero_columns():
    cfg = {"kind": "ms", "a": -1.3, "b": 1.3, "family": "B", "axis": 0.3}
    X = np.random.default_rng(0).uniform(-1, 1, (800, 1))
    _, c2, c2nz = ML.fit([cfg], 128, X, np.sin(3 * X[:, 0]))
    assert c2 > 1e12 and c2nz < 1e8
