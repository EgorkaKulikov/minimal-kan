"""T-ML-12: tie rule of -e-p10 (m-b) in the outcome of analyse_tml12_L.py.

rule-conflicts 2026-10-22 (T-ML-12 r14) closed the conflict between -e-p10 ('ties in more than 50 % of the
cells of a base -> difference not established') and -p14 (equivalence counted over all non-excluded cells,
ties included) in favour of -e-p10. These tests pin that reading.
"""
import importlib.util
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
SCRIPT = os.path.join(ROOT, "experiments", "grant_kan", "T-ML-12", "scripts", "analyse_tml12_L.py")


def _load():
    spec = importlib.util.spec_from_file_location("an12_ties", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(SCRIPT))
    spec.loader.exec_module(mod)
    return mod


AN = _load()


def test_ties_over_half_give_not_established_even_inside_band():
    # 12 cells, 10 ties: median rho and CI inside [0.8, 1.25] -> without the rule this is 'equivalence'
    rhos = [1.0] * 10 + [1.05, 0.97]
    assert AN._outcome(1, 1, rhos, False, n_ties=0) == "equivalence"
    assert AN._outcome(1, 1, rhos, False, n_ties=10) == "difference not established"


def test_exactly_half_ties_keeps_equivalence():
    rhos = [1.0] * 6 + [1.02, 0.98, 1.01, 0.99, 1.03, 0.97]
    assert AN._outcome(3, 3, rhos, False, n_ties=6) == "equivalence"
    assert AN._outcome(3, 3, rhos, False, n_ties=7) == "difference not established"


def test_rule_applies_before_win_and_loss():
    rhos = [1.0] * 7 + [2.0] * 5
    assert AN._outcome(5, 0, rhos, True, n_ties=7) == "difference not established"
    assert AN._outcome(5, 0, rhos, True, n_ties=5) == "win"


def test_frozen_full_analysis_has_no_equivalence_with_majority_ties():
    path = os.path.join(ROOT, "experiments", "grant_kan", "T-ML-12", "raw", "L", "full-analysis.json")
    if not os.path.exists(path):
        return
    an = json.load(open(path))
    p14 = an["hypotheses_p14"]
    rows = list(p14["H12-B"].values()) + [r for d in p14["H12-G"].values() for r in d.values()]
    rows += [row for e in an["hypotheses"].values() if isinstance(e, dict) and "bases" in e
             for row in e["bases"].values()]
    for r in rows:
        assert "n_ties" in r
        if r["outcome"] == "equivalence":
            assert r["n_ties"] * 2 <= len(r.get("rhos") or []) or r["n_ties"] == 0
    assert p14["H12-B"]["0.001"]["outcome"] == "difference not established"
    assert p14["H12-G"]["fourier"]["0.001"]["outcome"] == "difference not established"
    assert p14["H12-G"]["fourier_per"]["0.001"]["outcome"] == "difference not established"
