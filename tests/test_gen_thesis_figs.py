"""Tests of gen_thesis_figs (thesis figures of the ML paper) on synthetic rows in the real schema.

Region rows and the region JSON are built by the REAL analyse_region12 functions; the H12-B JSON by the
REAL analyse_tml12_L.hypotheses_p14. Placeholder PDFs go to the pytest temp dir only.
"""
import hashlib
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
EXP = os.path.join(ROOT, "experiments", "grant_kan")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    return mod


AN12 = _load(os.path.join(EXP, "T-ML-12", "scripts", "analyse_tml12_L.py"), "an12_th")
RG = _load(os.path.join(EXP, "T-ML-12", "scripts", "analyse_region12.py"), "rg_th")
GT = _load(os.path.join(EXP, "paper_gen", "gen_thesis_figs.py"), "gt_th")

TARGETS = [f"c_{a}{b}_{lv}" for a in "hd" for b in "kp" for lv in ("low", "mid", "high")]
METHODS = GT.METHODS
PS = (16, 32, 64, 128, 256, 512)
SLOPE = {"phi_hat": 3.0, "B": 2.0, "bspl3": 2.5, "cheb": 1.5, "fourier": 1.2, "fourier_per": 1.3, "rbf": 1.0}


def _rows(tag=True):
    rows = []
    for t in TARGETS:
        kind = "peak" if "p_" in t else "kink"
        for m in METHODS:
            for P in PS:
                v = 10.0 / P ** SLOPE[m]
                fin = [{"status": "ok", "seed": s, "rmse": v * (1 + 0.01 * s), "sing": {"kind": kind},
                        "away": {d: {"rmse": 0.5 * v * (1 + 0.01 * s), "max": v, "n": 100}
                                 for d in ("0.05", "0.1", "0.2")}} for s in range(10)]
                r = {"target": t, "cls": "mixed", "method": m, "P_budget": P, "status": "ok", "final": fin,
                     "chosen": ["T[gamma=8.5][-1,1]"] * 10}
                if tag:
                    r["region_addendum"] = "T-ML-12L-p1"
                rows.append(r)
    return rows


def _analysis():
    ratios = {}
    for t in TARGETS:
        for e in ("0.001", "1e-05"):
            for b, rho in (("B", 3.0), ("bspl3", 1.8), ("cheb", 0.9), ("fourier", 1.1), ("fourier_per", 1.0),
                           ("rbf", 4.0)):
                ratios[f"cond2_nz|{t}|{b}|{e}"] = {"rho": rho, "sign": 1 if rho > 1 else -1, "k_cons": rho / 2,
                                                   "note": ""}
    ct = AN12.cheb_testable(ratios)
    return {"hypotheses_p14": AN12.hypotheses_p14(ratios, ct)}


def _times(path):
    with open(path, "w") as f:
        for m in ("phi_hat", "bspl3_s", "cheb_loop", "cheb_vec", "fourier", "rbf"):
            for K in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
                base = 1e-4 if m in ("phi_hat", "bspl3_s") else 1e-5 * K
                rec = {"method": m, "family": "T" if m == "phi_hat" else None, "K": K, "d_in": 1,
                       "threads": 1, "prec": "f64", "valid": True, "fwd_med": base, "fb_med": 3 * base}
                f.write(json.dumps(rec) + "\n")


def _region(rows):
    cells = RG.hl_cells(rows)
    return {"HL": RG.outcome(cells), "cells": cells}


@pytest.fixture
def inputs(tmp_path):
    raw = tmp_path / "full.jsonl"
    with open(raw, "w") as f:
        for r in _rows():
            f.write(json.dumps(r) + "\n")
    an = tmp_path / "full-analysis.json"
    json.dump(_analysis(), open(an, "w"), default=float)
    tm = tmp_path / "time12c.jsonl"
    _times(tm)
    rg = tmp_path / "region.json"
    json.dump(_region(GT.load_rows(str(raw), tag="T-ML-12L-p1")), open(rg, "w"), default=float)
    return raw, an, tm, rg


def _run(inputs, out, synthetic=True):
    raw, an, tm, rg = inputs
    args = ["--l-raw", str(raw), "--l-analysis", str(an), "--times", str(tm), "--region", str(rg),
            "--out", str(out)] + (["--synthetic"] if synthetic else [])
    return GT.main(args)


def test_all_three_figures(inputs, tmp_path):
    out = tmp_path / "gen"
    w = _run(inputs, out)
    assert sorted(os.path.basename(x) for x in w) == ["thesis_cost.tex", "thesis_local.tex", "thesis_params.tex"]
    for n in ("thesis_params", "thesis_cost", "thesis_local"):
        assert (out / f"{n}.pdf").stat().st_size > 2000
        tex = (out / f"{n}.tex").read_text()
        assert rf"\label{{fig:{n.replace('_', '-')}}}" in tex and f"generated/{n}.pdf" in tex
        assert "parity" not in tex.lower()


def test_deterministic(inputs, tmp_path):
    h = []
    for d in ("g1", "g2"):
        _run(inputs, tmp_path / d)
        h.append({n: hashlib.sha256((tmp_path / d / f"{n}.pdf").read_bytes()).hexdigest()
                  for n in ("thesis_params", "thesis_cost", "thesis_local")})
    assert h[0] == h[1]


def test_synthetic_refuses_manuscript_dir(inputs):
    with pytest.raises(SystemExit):
        GT.main(["--l-raw", str(inputs[0]), "--synthetic", "--out", GT.G.DEFAULT_OUT])


def test_curves_and_cost_values(inputs):
    rows = GT.load_rows(str(inputs[0]))
    cv = GT.rmse_curves(rows)
    assert set(cv) == set(GT.REPR) and [P for P, _ in cv["c_hk_mid"]["phi_hat"]] == list(PS)
    e0 = cv["c_hk_mid"]["phi_hat"][0][1]
    assert abs(e0 - 10.0 / 16 ** 3 * 1.045) < 1e-12           # median of seeds 0..9 (x1.04, x1.05)
    times = GT.load_times(str(inputs[2]))
    assert GT.time_at(times, "cheb", 64, 1, idx=1) == pytest.approx(64e-5)     # min(loop, vec)
    assert GT.time_at(times, "cheb", 48, 1, idx=1) == pytest.approx(48e-5, rel=1e-9)  # log-log interp
    assert GT.time_at(times, "fourier_per", 32, 1, idx=2) == pytest.approx(3 * 32e-5)
    assert GT.time_at(times, "phi_hat", 4096, 1) is None      # outside the measured range


def test_local_uses_region_cells(inputs):
    rows = GT.load_rows(str(inputs[0]), tag="T-ML-12L-p1")
    cv = GT.away_curves(rows)
    bg = GT.best_global(cv["c_hk_mid"])
    assert bg[0][1] == pytest.approx(min(cv["c_hk_mid"][b][0][1] for b in GT.GLOBAL))
    reg = json.load(open(inputs[3]))
    assert all(c["status"] == "ok" for c in reg["cells"].values())
