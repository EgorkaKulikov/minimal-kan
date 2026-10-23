"""Tests of protocol T-ML-12 r14 (T-ML-12-p14): headline H12-B vs the best local polynomial base per
class-C cell (intersection-union), secondary H12-G vs each global base; fake ratio data only."""
import importlib.util
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

SCR = os.path.join(os.path.dirname(__file__), "..", "experiments", "grant_kan", "T-ML-12", "scripts")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AN = _load("analyse_tml12_L")
CHEB_OK = {"0.001": {"testable": True}, "1e-05": {"testable": True}}
CHEB_NO = {"0.001": {"testable": False}, "1e-05": {"testable": False}}


def _r(rho, note=""):
    sign = 0 if (isinstance(rho, float) and math.isnan(rho)) else (1 if rho > 1 else (-1 if rho < 1 else 0))
    if note.startswith("tie"):
        sign = 0
    return {"rho": rho, "sign": sign, "k_cons": max(rho / 2, 0.0) if math.isfinite(rho) else rho, "note": note}


def _ratios(per_base, n=12, eps=(1e-3, 1e-5)):
    """per_base: {base: list of n rhos (or (rho, note))} applied to targets c_00..c_{n-1} at every eps."""
    out = {}
    for b, vals in per_base.items():
        for i, v in enumerate(vals[:n]):
            rho, note = v if isinstance(v, tuple) else (v, "")
            for e in eps:
                out[f"cond2_nz|c_{i:02d}|{b}|{e:g}"] = _r(rho, note)
    return out


def test_best_local_is_min_rho_and_sign():
    r = _ratios({"B": [3.0] * 12, "bspl3": [1.5] * 6 + [0.5] * 6})
    cells = AN.best_local_cells(r, 1e-3)
    assert len(cells) == 12
    assert all(c["best"] == "bspl3" for c in cells.values())
    assert sum(c["sign"] == 1 for c in cells.values()) == 6
    assert sum(c["sign"] == -1 for c in cells.values()) == 6


def test_h12b_win_requires_beating_both_local_bases():
    # phi beats B in all 12 cells but loses to bspl3 in 3 -> 9/3 at n=12: p=0.146, no win
    r = _ratios({"B": [4.0] * 12, "bspl3": [2.0] * 9 + [0.7] * 3})
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]
    assert h["0.001"]["pos"] == 9 and h["0.001"]["neg"] == 3
    assert h["0.001"]["outcome"] == "difference not established"
    # 11/1 -> p=0.00635 <= 0.025 (Holm step 1) and the other eps also 11/1 <= 0.05 -> win at both
    r = _ratios({"B": [4.0] * 12, "bspl3": [2.0] * 11 + [0.7]})
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]
    assert h["0.001"]["outcome"] == "win" and h["1e-05"]["outcome"] == "win"


def test_h12b_thresholds_holm_two():
    # 10/2 at both eps: p=0.0386 > 0.025 -> Holm stops at step 1 -> no win
    r = _ratios({"B": [2.0] * 10 + [0.5] * 2, "bspl3": [3.0] * 10 + [0.5] * 2})
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]
    assert not h["0.001"]["holm_reject"] and h["0.001"]["outcome"] == "difference not established"


def test_h12b_equivalence_band():
    vals = [0.95, 1.05, 0.98, 1.02, 0.97, 1.03, 0.99, 1.01, 0.96, 1.04, 1.0 + 1e-6, 1.0 - 1e-6]
    r = _ratios({"B": [3.0] * 12, "bspl3": vals})
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]["0.001"]
    assert h["outcome"] == "equivalence"
    lo, hi = h["ci"]
    assert 0.8 <= lo and hi <= 1.25


def test_h12b_excluded_and_tie_cells():
    nan = float("nan")
    r = _ratios({"B": [(nan, "both censored: excluded")] * 2 + [2.0] * 10,
                 "bspl3": [(nan, "both censored: excluded")] * 2 + [(1.1, "tie: both medians in one grid "
                                                                     "interval (m-b)")] + [3.0] * 9})
    cells = AN.best_local_cells(r, 1e-3)
    assert "c_00" not in cells and "c_01" not in cells           # every local base excluded -> no cell
    assert cells["c_02"]["sign"] == 0                           # best local base is a tie -> sign 0
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]["0.001"]
    assert h["n"] == 9 and h["pos"] == 9


def test_h12g_separate_families_and_cheb_untestable():
    r = _ratios({"B": [3.0] * 12, "bspl3": [3.0] * 12, "cheb": [0.5] * 12, "fourier": [1.0] * 12,
                 "fourier_per": [0.6] * 12, "rbf": [5.0] * 12})
    hp = AN.hypotheses_p14(r, CHEB_OK)
    assert hp["H12-B"]["1e-05"]["outcome"] == "win"
    g = hp["H12-G"]
    assert g["cheb"]["0.001"]["outcome"] == "loss"              # losses are reported, not hidden
    assert g["rbf"]["0.001"]["outcome"] == "win"
    assert g["fourier"]["0.001"]["n"] == 0 and g["fourier"]["0.001"]["untestable"]
    hp2 = AN.hypotheses_p14(r, CHEB_NO)
    assert hp2["H12-G"]["cheb"]["0.001"]["outcome"] == "not testable"
    assert hp2["H12-B"] == hp["H12-B"] or hp2["H12-B"]["1e-05"]["outcome"] == "win"   # H12-B independent of cheb


def test_superseded_r9_function_unchanged():
    r = _ratios({"B": [3.0] * 12, "bspl3": [3.0] * 12, "cheb": [0.5] * 12, "fourier": [2.0] * 12,
                 "fourier_per": [2.0] * 12, "rbf": [2.0] * 12})
    h = AN.hypotheses(r, CHEB_OK)
    assert not h["1e-05"]["H12"]["accepted"]                    # r9 IU over all bases fails on cheb


# ---- p14 fixes after critique r14 (M2, M3, minors) ----
def _ratios_eps(per_eps):
    """per_eps: {eps: {base: list of (rho, k_cons, note)}} -> ratios with targets c_00.. per eps."""
    out = {}
    for e, per_base in per_eps.items():
        for b, vals in per_base.items():
            for i, (rho, k, note) in enumerate(vals):
                sign = 0 if note.startswith("tie") else (1 if rho > 1 else (-1 if rho < 1 else 0))
                out[f"cond2_nz|c_{i:02d}|{b}|{e:g}"] = {"rho": rho, "sign": sign, "k_cons": k, "note": note}
    return out


def test_m3_k_cons_is_min_over_candidates():
    r = _ratios_eps({1e-3: {"B": [(1.5, 1.0, "")], "bspl3": [(1.6, 0.7, "")]}})
    c = AN.best_local_cells(r, 1e-3)["c_00"]
    assert c["best"] == "B" and c["k_cons"] == 0.7 and c["n_cand"] == 2


def test_m2_n6_no_win_at_step1():
    six = [(2.0, 1.0, "")] * 6
    r = _ratios_eps({1e-3: {"B": six, "bspl3": six}, 1e-5: {"B": six, "bspl3": six}})
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]
    for e in ("0.001", "1e-05"):
        assert h[e]["n"] == 6 and not h[e]["untestable"]
        assert abs(h[e]["p"] - 0.03125) < 1e-12
        assert not h[e]["holm_reject"] and h[e]["outcome"] != "win"


def test_m2_n6_win_only_at_step2():
    twelve = [(2.0, 1.0, "")] * 11 + [(0.5, 0.25, "")]
    six = [(2.0, 1.0, "")] * 6
    r = _ratios_eps({1e-3: {"B": twelve, "bspl3": twelve}, 1e-5: {"B": six, "bspl3": six}})
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]
    assert h["0.001"]["outcome"] == "win"          # step 1: 11/12, p = 0.0063 <= 0.025
    assert h["1e-05"]["outcome"] == "win"          # step 2: 6/6, p = 0.031 <= 0.05


def test_m2_n5_untestable():
    five = [(2.0, 1.0, "")] * 5
    twelve = [(2.0, 1.0, "")] * 12
    r = _ratios_eps({1e-3: {"B": twelve, "bspl3": twelve}, 1e-5: {"B": five, "bspl3": five}})
    h = AN.hypotheses_p14(r, CHEB_OK)["H12-B"]
    assert h["1e-05"]["untestable"] and h["1e-05"]["p"] == 1.0 and h["1e-05"]["outcome"] != "win"


def test_minor_single_candidate_count_and_cheb_line_and_label():
    nan = float("nan")
    B = [(2.0, 1.0, "")] * 12
    b3 = [(nan, nan, "both censored: excluded")] * 3 + [(3.0, 1.5, "")] * 9
    cheb = [(nan, nan, "Chebyshev did not reach eps: excluded (NB1)")] * 2 + [(0.5, 0.25, "")] * 10
    rbf = [(5.0, 2.5, "")] * 12
    per = {"B": B, "bspl3": b3, "cheb": cheb, "rbf": rbf}
    r = _ratios_eps({1e-3: per, 1e-5: per})
    hp = AN.hypotheses_p14(r, CHEB_OK)
    assert hp["H12-B"]["0.001"]["n_single_candidate"] == 3
    line = hp["H12-G"]["cheb"]["0.001"]["cheb_line"]
    assert "reached eps=0.001 in 10 cells" in line and "won 0 / lost 10" in line and "not reached 2" in line
    assert hp["H12-G"]["rbf"]["0.001"]["outcome"] == "win"
    assert hp["H12-G"]["rbf"]["0.001"]["label"] == "secondary, no correction across bases"
    assert hp["H12-G"]["cheb"]["0.001"]["label"] is None


# ---- closure-check minors (critique r14 closure, 2026-10-22) ----
def test_cheb_line_counts_only_nonexcluded_cells():
    both = "both censored: excluded"
    n1c = "censored base with a failed / not-computed node: excluded (N1(c))"
    nb1 = "Chebyshev did not reach eps: excluded (NB1)"
    vals = [2.0] * 7 + [(1.0, nb1), (1.0, nb1), (1.0, both), (1.0, n1c), (1.0, n1c)]
    r = _ratios({"cheb": vals, "B": [2.0] * 12, "bspl3": [2.0] * 12,
                 "fourier": [2.0] * 12, "fourier_per": [2.0] * 12, "rbf": [2.0] * 12})
    g = AN.hypotheses_p14(r, CHEB_OK)["H12-G"]["cheb"]["0.001"]
    c = g["cheb_counts"]
    assert c == {"reached": 7, "won": 7, "lost": 0, "not_reached": 2, "both_censored": 1, "n1c": 2}
    assert "reached eps=0.001 in 7 cells" in g["cheb_line"]
    assert "excluded both censored 1" in g["cheb_line"] and "excluded N1(c) 2" in g["cheb_line"]


def test_superseded_h12_has_formal_outcome():
    bases = {"B": [3.0] * 12, "bspl3": [3.0] * 12, "cheb": [3.0] * 12,
             "fourier": [3.0] * 12, "fourier_per": [3.0] * 12, "rbf": [3.0] * 12}
    h = AN.hypotheses(_ratios(bases), CHEB_OK)
    assert h["0.001"]["H12"]["outcome"] == "win" and h["0.001"]["H12"]["loss_vs"] == []
    assert all(x["outcome"] == "win" for x in h["0.001"]["bases"].values())
    bases["fourier_per"] = [0.4] * 12                     # loss against periodic Fourier
    h = AN.hypotheses(_ratios(bases), CHEB_OK)
    assert h["0.001"]["bases"]["fourier_per"]["outcome"] == "loss"
    assert h["0.001"]["H12"]["outcome"] == "difference not established"
    assert h["0.001"]["H12"]["loss_vs"] == ["fourier_per"]


def test_superseded_outcome_rule():
    so = AN.superseded_outcome
    assert so([]) == "not testable"
    assert so(["win", "win"]) == "win"
    assert so(["equivalence", "equivalence"]) == "equivalence"
    assert so(["loss", "loss"]) == "loss"
    assert so(["win", "equivalence"]) == "difference not established"
