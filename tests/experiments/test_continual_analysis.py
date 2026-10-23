"""Tests for the T-ML-13 analysis (analyse_t13.py, make_tables_t13.py) on SYNTHETIC raw files only.
Every outcome branch of protocol p3 (p2 by reference) is exercised: win / not established /
equivalence / loss / not testable, partial H1, partial H2 (descriptive sweep), ties, verification
cells, rule 12, N2 retain rule, thresholds table of p2."""
import json
import math
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "paper-ml", "T-ML-13"))
import analyse_t13 as A    # noqa: E402
import t13stats as ST      # noqa: E402
import t13core as T        # noqa: E402

GL, LO, REM = A.GLOBAL, A.LOCAL, A.REMEDY


def R_for(acc_log, bwt=0.1, T_=4):
    """4x4 matrix with ACC_log = acc_log and BWT_log = bwt exactly; diag = 10**(acc_log - bwt)."""
    R = np.full((T_, T_), 1.0)
    for j in range(T_):
        R[j, j] = 10 ** (acc_log - bwt)
    R[T_ - 1, :] = 10 ** acc_log
    R[T_ - 1, T_ - 1] = 10 ** acc_log
    for j in range(T_ - 1):
        R[j, j] = 10 ** (acc_log - bwt)
    return R


def write_raw(tmp, spec, stages=("main",), seeds=range(1, 11), cells=None, noise=0.0, seed_rng=0):
    """spec(cell, method, variant) -> (acc_log, bwt). Writes full_<cell>.jsonl + state."""
    rng = random.Random(seed_rng)
    cells = cells or (A.HYP_CELLS + A.DESC_CELLS)
    methods = [("phi_hat", "naive"), ("phi_hat", "replay"), ("ms_oracle", "naive"),
               ("B", "naive"), ("bspl3", "naive")] + [(m, v) for m in GL for v in ("naive", "replay", "ewc")]
    for c in cells:
        with open(os.path.join(tmp, f"full_{c}.jsonl"), "w") as f:
            for st in stages:
                ss = seeds if st == "main" else (1, 2, 3)
                for s in ss:
                    for m, v in methods:
                        a, b = spec(c, m, v, st)
                        a += noise * rng.uniform(-1, 1)
                        R = R_for(a, b)
                        f.write(json.dumps({"stage": st, "method": m, "variant": v, "seed": s, "R": R.tolist(),
                                            "diverged": False}) + "\n")
        state = {"lambda": {m: {"lam": 1.0, "edge": False} for m in GL},
                 "buffer": {m: {"B": 200} for m in GL + ("phi_hat",) + LO},
                 "spaces": {m: {"K_eff": 16} for m in GL + ("phi_hat",) + LO}}
        json.dump(state, open(os.path.join(tmp, f"full_{c}_state.json"), "w"))


def test_metrics_match_t13core():
    rng = np.random.default_rng(0)
    for _ in range(5):
        R = 10 ** rng.uniform(-6, 0, (4, 4))
        a, b = A.metrics(R.tolist()), T.metrics(R)
        for k in ("ACC_log", "ACC", "BWT_log", "F"):
            assert a[k] == pytest.approx(b[k], rel=1e-12)


def test_thresholds_match_protocol_table():
    assert ST.holm_thresholds(12, 4) == [11, 11, 11, 10]
    assert ST.holm_thresholds(11, 4) == [10, 10, 10, 10]
    assert ST.holm_thresholds(10, 4) == [10, 10, 9, 9]
    assert ST.holm_thresholds(12, 2) == [11, 10]
    assert ST.holm_thresholds(11, 2) == [10, 10]
    assert ST.holm_thresholds(10, 2) == [9, 9]
    assert ST.min_concordant(12, 0.05) == 10
    assert ST.min_concordant(11, 0.05) == 10
    assert ST.min_concordant(10, 0.05) == 9
    assert ST.sign_test_p(11, 1) == pytest.approx(6.35e-3, rel=1e-2)


def test_decide_branches():
    assert ST.decide([0.5] * 12)["outcome"] == "win"
    assert ST.decide([-0.5] * 12)["outcome"] == "loss"
    assert ST.decide([0.5, -0.5] * 6)["outcome"] == "not_established"
    eq = ST.decide([0.01, -0.01] * 6)
    assert eq["outcome"] == "equivalence" and 0.8 <= eq["median_r"] <= 1.25
    assert ST.decide([0.5] * 9)["outcome"] == "not_testable"
    t = ST.decide([0.5] * 10 + [0.0, 1e-14])   # ties excluded: n = 10
    assert t["n"] == 10 and t["n_ties"] == 2 and t["outcome"] == "win"


def _base_spec(ms=-3.0, other=-2.0, remedy=-2.0, local=-3.0, bwt_ms=0.1, bwt_g=1.0):
    def spec(c, m, v, st):
        if m == "phi_hat" and v == "naive":
            return ms, bwt_ms
        if m in LO:
            return local, bwt_ms
        if m in GL and v == "naive":
            return other, bwt_g
        if m in GL:
            return remedy, 0.1
        return -3.0, 0.1
    return spec


def test_full_win_wordings(tmp_path):
    write_raw(str(tmp_path), _base_spec(local=-3.0 + 0.0))
    res = A.analyse(str(tmp_path))
    assert all(res["H1"][m]["outcome"] == "win" for m in GL)
    assert res["H2"]["outcome"] == "win"
    assert "lower average log-error than naive Chebyshev-, Fourier-, RBF-KANs and MLPs" in res["wording"]["H1"]
    assert "12 of 12" in res["wording"]["H1"] and A.SCOPE in res["wording"]["H1"]
    assert "per-cell best of eight" in res["wording"]["H2"]
    # local equal -> H1-lok not a win -> shared-locality wording
    assert res["H1_lok"]["B"]["outcome"] != "win"
    assert "shared by B-spline KANs" in res["wording"]["H1_lok"]
    assert res["retain"]["ms_retains"] is True


def test_partial_H1_lists_only_beaten(tmp_path):
    def spec(c, m, v, st):
        if m == "phi_hat" and v == "naive":
            return -3.0, 0.1
        if m in ("cheb", "fourier_per") and v == "naive":
            return -2.0, 1.0
        if m in ("rbf", "mlp") and v == "naive":
            i = A.HYP_CELLS.index(c) if c in A.HYP_CELLS else 0
            return (-3.0 + (0.5 if i % 2 else -0.5)), 1.0
        if m in GL:
            return -4.0, 0.1
        return -3.0, 0.1
    write_raw(str(tmp_path), spec)
    res = A.analyse(str(tmp_path))
    assert res["H1"]["cheb"]["outcome"] == "win" and res["H1"]["fourier_per"]["outcome"] == "win"
    assert res["H1"]["rbf"]["outcome"] == "not_established"
    w = res["wording"]["H1"]
    assert "than naive Chebyshev and Fourier" in w and "against RBF and MLP the difference is not established" in w
    assert res["H2"]["outcome"] == "loss"
    assert "more accurate than minimal splines in 12 of 12 cells" in res["wording"]["H2"]


def test_H2_not_established_with_descriptive_sweep_and_equivalence(tmp_path):
    def spec(c, m, v, st):
        i = A.HYP_CELLS.index(c) if c in A.HYP_CELLS else 0
        if m == "phi_hat" and v == "naive":
            return -3.0, 0.1
        if m in GL and v == "naive":
            return -2.0, 1.0
        if m == "cheb" and v == "replay":
            return -3.0 + (0.5 if i % 2 else -0.5), 0.1    # mixed -> best remedy, not established
        if m in GL:
            return -1.0, 0.1                               # always worse (descriptive sweep)
        return -3.0, 0.1
    write_raw(str(tmp_path), spec)
    res = A.analyse(str(tmp_path))
    assert res["H2"]["outcome"] == "not_established"
    w = res["wording"]["H2"]
    assert "we do not claim an advantage over these remedies" in w and "Descriptively" in w
    assert "cheb_replay" not in w

    def spec_eq(c, m, v, st):
        i = A.HYP_CELLS.index(c) if c in A.HYP_CELLS else 0
        if m == "phi_hat" and v == "naive":
            return -3.0, 0.1
        if m == "cheb" and v == "replay":
            return -3.0 + (0.01 if i % 2 else -0.01), 0.1
        if m in GL and v != "naive":
            return -1.0, 0.1
        return -2.0, 1.0
    p2 = tmp_path / "eq"
    p2.mkdir()
    write_raw(str(p2), spec_eq)
    r2 = A.analyse(str(p2))
    assert r2["H2"]["outcome"] == "equivalence"
    assert "match the per-cell best of eight" in r2["wording"]["H2"]


def test_untestable_when_cells_missing(tmp_path):
    write_raw(str(tmp_path), _base_spec(), cells=A.HYP_CELLS[:9])
    res = A.analyse(str(tmp_path))
    assert res["H2"]["outcome"] == "not_testable"
    assert all(res["H1"][m]["outcome"] == "not_testable" for m in GL)
    assert set(res["missing_cells"]) >= set(A.HYP_CELLS[9:])
    assert res["retain"]["usable"] is False and res["retain"]["ms_retains"] is False


def test_verification_cells_excluded(tmp_path):
    def spec(c, m, v, st):
        if c == "s_low-edge" and v == "naive" and m in ("phi_hat", "cheb"):
            return -14.0, 0.0      # both < 1e-13 -> verification for this comparison
        return _base_spec()(c, m, v, st)
    write_raw(str(tmp_path), spec)
    res = A.analyse(str(tmp_path))
    assert res["H1"]["cheb"]["n"] == 11 and res["H1"]["fourier_per"]["n"] == 12


def test_best_remedy_tie_order():
    M = {}
    for mv in REM:
        M[mv] = {1: {"m": {"ACC_log": -2.0, "ACC": 0.01, "BWT_log": 0, "F": 1}, "R": [[1]], "diverged": False}}
    assert A.best_remedy(M) == ("cheb", "replay")
    M[("rbf", "ewc")][1]["m"]["ACC"] = 0.001   # same ACC_log, smaller ACC wins the tie
    assert A.best_remedy(M) == ("rbf", "ewc")


def test_rule12_switch(tmp_path):
    def spec(c, m, v, st):
        if st == "double" and m == "cheb" and v == "naive" and c == "s_low-edge":
            return -4.0, 1.0    # sign flips in one hypothesis cell under the doubled budget
        return _base_spec()(c, m, v, st)
    write_raw(str(tmp_path), spec, stages=("main", "double"))
    res = A.analyse(str(tmp_path))
    assert res["rule12"]["switch_to_double"] is True and res["stage_used"] == "double"
    p2 = tmp_path / "noswitch"
    p2.mkdir()
    write_raw(str(p2), _base_spec(), stages=("main", "double"))
    assert A.analyse(str(p2))["rule12"]["switch_to_double"] is False


def test_retain_rule_not_allowed(tmp_path):
    write_raw(str(tmp_path), _base_spec(bwt_ms=0.5))   # BWT_log > log10 2 in every cell
    res = A.analyse(str(tmp_path))
    assert res["retain"]["ms_retains"] is False
    assert "NOT allowed" in res["wording"]["retain_rule"]


def test_tables_and_md(tmp_path):
    write_raw(str(tmp_path), _base_spec())
    res = A.analyse(str(tmp_path))
    out = tmp_path / "a.json"
    json.dump(A.to_jsonable(res), open(out, "w"))
    A.write_md(res, str(tmp_path / "r.md"))
    assert "implementer, not validated" in open(tmp_path / "r.md").read()
    import make_tables_t13 as MT
    r = json.load(open(out))
    for fn in (MT.tab_hyp, MT.tab_cells, MT.tab_bwt):
        s = fn(r)
        assert s.count(r"\begin{table}") == 1 and r"\bottomrule" in s
    MT.figure(r, str(tmp_path / "f.pdf"))
    assert os.path.getsize(tmp_path / "f.pdf") > 1000
