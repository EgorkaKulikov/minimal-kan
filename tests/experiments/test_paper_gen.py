"""Tests of the ML-paper result generators (experiments/paper-ml/paper_gen) on synthetic JSON.

The synthetic analysis files are produced by the REAL analysis functions where possible
(analyse_tml12_L.hypotheses_p14 / cheb_testable on fake ratios; analyse_region12.hl_cells / outcome /
descriptive / local_wording on fake rows; analyse12c.verdict on fake rows), so the generators are tested against the
actual output schema, not a hand-written copy of it. No real experiment data are read.
"""
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
EXP = os.path.join(ROOT, "experiments", "paper-ml")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    return mod


AN12 = _load(os.path.join(EXP, "T-ML-12", "scripts", "analyse_tml12_L.py"), "an12_pg")
RG = _load(os.path.join(EXP, "T-ML-12", "scripts", "analyse_region12.py"), "rg_pg")
AN12C = _load(os.path.join(EXP, "T-ML-12c", "analyse12c.py"), "an12c_pg")
G12 = _load(os.path.join(EXP, "paper_gen", "gen_tml12.py"), "g12")
G12C = _load(os.path.join(EXP, "paper_gen", "gen_tml12c.py"), "g12c")
G12L = _load(os.path.join(EXP, "paper_gen", "gen_tml12L.py"), "g12l")

TARGETS = [f"c_{a}{b}_{lv}" for a in "hd" for b in "kp" for lv in ("low", "mid", "high")]
METHODS = ("phi_hat", "B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")


def _ratio(rho, note=""):
    s = 1 if rho > 1 else (-1 if rho < 1 else 0)
    return {"rho": rho, "sign": s, "k_cons": rho / 2, "note": note}


PREAMBLE = (r"\documentclass{article}\usepackage{booktabs,graphicx,amsmath,amssymb}"
            r"\providecommand{\botrule}{\bottomrule}\begin{document}")


def _braces_ok(tex):
    depth = 0
    for i, ch in enumerate(tex):
        if ch in "{}" and (i == 0 or tex[i - 1] != "\\"):
            depth += 1 if ch == "{" else -1
            assert depth >= 0
    return depth == 0


def check_latex(tmp_path, files, figs=()):
    """Compile the generated fragments in a tiny standalone document (pdflatex), else check braces."""
    for f in files:
        tex = open(f).read()
        assert _braces_ok(tex), f
        assert "|" not in "".join(l for l in tex.split("\n") if l.startswith(r"\begin{tabular}"))
        assert "parity" not in tex.lower()
    if shutil.which("pdflatex") is None:
        return
    d = tmp_path / "doc"
    d.mkdir(exist_ok=True)
    (d / "generated").mkdir(exist_ok=True)
    for g in figs:
        shutil.copy(g, d / "generated" / os.path.basename(g))
    body = "\n".join(r"\input{" + os.path.abspath(f) + "}\\clearpage" for f in files)
    (d / "t.tex").write_text(PREAMBLE + "\n" + body + "\n\\end{document}\n")
    p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=d,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-3000:]


def fake_tml12_analysis():
    rnd = random.Random(1)
    ratios, cells = {}, {}
    for t in TARGETS:
        for e in ("0.001", "1e-05"):
            for b, rho in (("B", 2.5), ("bspl3", 1.6), ("cheb", 0.9), ("fourier", 1.0), ("fourier_per", 0.8),
                           ("rbf", 3.0)):
                note = AN12.NB1_NOTE if (b == "cheb" and t.endswith("high")) else ""
                ratios[f"cond2_nz|{t}|{b}|{e}"] = _ratio(rho * (1 + 0.1 * rnd.random()), note)
            ratios[f"cond2_nz|{t}|B|{e}"] = _ratio(1.0) if t == "c_hk_low" else ratios[f"cond2_nz|{t}|B|{e}"]
            for m in METHODS:
                cells[f"cond2_nz|{t}|{m}|{e}"] = {"median": float(rnd.choice([48, 96, 192, 384])),
                                                  "node": 96, "censored": rnd.choice([0, 0, 1]), "n": 10,
                                                  "has_fail": 0, "pe": []}
    ct = AN12.cheb_testable(ratios)
    return {"cells": cells, "ratios": ratios, "cheb_testable": ct, "hypotheses": AN12.hypotheses(ratios, ct),
            "hypotheses_p14": AN12.hypotheses_p14(ratios, ct)}


def fake_tml12_raw(path):
    with open(path, "w") as f:
        for t in G12.REPRESENTATIVE:
            for m in METHODS:
                for P in (8, 16, 32, 64, 128):
                    fin = [{"status": "ok", "rmse": 1.0 / P ** (2 if m == "phi_hat" else 1.5) * (1 + 0.01 * s),
                            "seed": s} for s in range(10)]
                    f.write(json.dumps({"target": t, "method": m, "P_budget": P, "status": "ok", "final": fin})
                            + "\n")


def test_gen_tml12(tmp_path):
    an = fake_tml12_analysis()
    ap = tmp_path / "full-analysis.json"
    json.dump(an, open(ap, "w"), default=float)
    raw = tmp_path / "full.jsonl"
    fake_tml12_raw(raw)
    out = tmp_path / "gen"
    w = G12.main([str(ap), "--raw", str(raw), "--out", str(out)])
    names = sorted(os.path.basename(x) for x in w)
    assert names == ["tml12_cells.tex", "tml12_cheb_line.tex", "tml12_curves.tex", "tml12_hb.tex",
                     "tml12_hg.tex", "tml12_superseded.tex"]
    assert (out / "tml12_curves.pdf").stat().st_size > 1000
    hp = an["hypotheses_p14"]
    hb = (out / "tml12_hb.tex").read_text()
    for col in ("$n$", "W/L/T", r"$p_{\mathrm{Holm}}$", r"$k_{\mathrm{cons}}$", "Outcome"):
        assert col in hb
    for e in ("0.001", "1e-05"):                 # outcomes copied from the analysis JSON
        x = hp["H12-B"][e]
        assert x["outcome"] in hb
        assert f"{x['pos']}/{x['neg']}/{len(x['cells']) - x['n']}" in hb
    assert hb.count("/1 &") >= 2                  # the tie target (c_hk_low) is counted as T
    assert r"\label{tab:params-b}" in hb and r"\toprule" in hb and hb.count(r"\\") == 1 + 2
    hg = (out / "tml12_hg.tex").read_text()
    assert hg.count(r"\\") == 1 + 4 * 2
    for b in ("Ch", "F", "Fp", "RBF"):
        assert f"\n{b} & " in hg
    c = hp["H12-G"]["cheb"]["1e-05"]["cheb_counts"]
    line = (f"Chebyshev reached $\\varepsilon$ in {c['reached']} cells; the minimal-spline edge won {c['won']} / "
            f"lost {c['lost']}; not reached {c['not_reached']}")
    assert c["not_reached"] == 4 and line in hg and line in (out / "tml12_cheb_line.tex").read_text()
    sup = (out / "tml12_superseded.tex").read_text()
    for e in ("0.001", "1e-05"):
        assert an["hypotheses"][e]["H12"]["outcome"] in sup
    assert r"\label{tab:params-superseded}" in sup
    cells_tex = (out / "tml12_cells.tex").read_text()
    assert cells_tex.count(r"\\") == 1 + len(TARGETS)
    check_latex(tmp_path, [out / n for n in names if n != "tml12_cheb_line.tex"],
                figs=[out / "tml12_curves.pdf"])


def fake_region_rows():
    """Synthetic p2-schema rows (tag T-ML-12L-p1 unchanged): kink and peak targets, a verification target,
    one global base stopped early (exercises the common node), and a target without enough ok seeds."""
    rows = []
    base = {"phi_hat": 1e-6, "B": 2e-6, "bspl3": 8e-7, "cheb": 1e-4, "fourier": 3e-4, "fourier_per": 2e-4,
            "rbf": 5e-5}
    for i, t in enumerate(TARGETS[:8] + ["c_zz_ver", "c_zz_nod", "a2"]):
        kind = "peak" if "p_" in t else "kink"
        for m in METHODS:
            v = 1e-15 if t == "c_zz_ver" else base[m] * (1 + 0.05 * i)
            nodes = (768, 1536) if not (m == "rbf" and t == TARGETS[0]) else (768,)   # rbf stops at 768
            for P in nodes:
                ok = 3 if (t == "c_zz_nod" and m == "phi_hat") else 10
                fin = [{"status": "ok" if s < ok else "fail", "seed": s, "sing": {"kind": kind},
                        "away": {d: {"rmse": v * (1 + 0.01 * s) * (1536 / P), "max": 3 * v, "n": 100}
                                 for d in ("0.05", "0.1", "0.2")}} for s in range(10)]
                rows.append({"target": t, "method": m, "P_budget": P, "status": "ok", "final": fin,
                             "region_addendum": "T-ML-12L-p1"})
    return rows


def fake_region_analysis(rows):
    """Exactly the JSON of analyse_region12.main, built by its own functions."""
    desc = {f"{d}|{m}|{k or 'all'}": {"global": RG.descriptive(rows, RG.GLOBAL, d, m, kind=k),
                                       "local": RG.descriptive(rows, RG.LOCAL, d, m, kind=k)}
            for d in ("0.05", "0.1", "0.2") for m in ("rmse", "max") for k in (None, "kink", "peak")}
    cells = RG.hl_cells(rows)
    return {"HL": RG.outcome(cells), "cells": cells, "descriptive": desc,
            "local_wording": RG.local_wording(desc["0.1|rmse|all"]["local"]["bspl3"]),
            "additive": {p: RG.hl_cells(rows, prefix=p) for p in ("a2", "a3")}}


def test_gen_tml12L(tmp_path):
    rows = fake_region_rows()
    an = fake_region_analysis(rows)
    ap = tmp_path / "region.json"
    json.dump(an, open(ap, "w"), default=float)
    out = tmp_path / "gen"
    w = G12L.main([str(ap), "--out", str(out)])
    names = ["tml12L_hl.tex", "tml12L_local.tex", "tml12L_sens.tex"]
    assert [os.path.basename(x) for x in w] == names
    hl = (out / "tml12L_hl.tex").read_text()
    assert G12L.G.outcome(an["HL"]["outcome"]) in hl and r"\label{tab:local}" in hl
    assert f"not counted: {an['HL']['n_verification']}" in hl and an["HL"]["n_verification"] == 1
    assert "c\\_zz\\_ver" in hl and "verification" in hl and "no data" in hl      # separate rows
    c0 = an["cells"][TARGETS[0]]                                    # common node: rbf stopped at 768
    assert c0["node"] == 768 and an["cells"][TARGETS[1]]["node"] == 1536
    assert "kink:" in hl and "peak:" in hl                          # subgroups in the note
    loc = (out / "tml12L_local.tex").read_text()
    assert r"\label{tab:local-bases}" in loc and "B3" in loc and "B2" in loc
    assert an["local_wording"] in G12L.WORDING and an["local_wording"].replace("singularity", "local feature") in loc
    for k in ("all", "kink", "peak"):
        assert f"\n{k} & " in loc
    sens = (out / "tml12L_sens.tex").read_text()
    assert r"\label{tab:local-sens}" in sens and all(f"${d}$" in sens for d in ("0.05", "0.1", "0.2"))
    for f in names:
        t = (out / f).read_text().lower()
        assert "comparable" not in t and "parity" not in t and "same way" not in t
    check_latex(tmp_path, [out / n for n in names])


def test_gen_tml12L_refuses_unfrozen_wording(tmp_path):
    an = fake_region_analysis(fake_region_rows())
    an["local_wording"] = "cubic B-spline edges are comparable"
    ap = tmp_path / "bad.json"
    json.dump(an, open(ap, "w"), default=float)
    with pytest.raises(ValueError):
        G12L.main([str(ap), "--out", str(tmp_path / "gen")])


def test_gen_tml12L_more_accurate_wording(tmp_path):
    rows = fake_region_rows()
    for r in rows:                                    # B3 ten times more accurate away from the singularity
        if r["method"] == "bspl3":
            for f in r["final"]:
                for d in f["away"].values():
                    d["rmse"] *= 0.01
    an = fake_region_analysis(rows)
    assert an["local_wording"] == "cubic B-spline edges are more accurate away from the singularity"
    ap = tmp_path / "r.json"
    json.dump(an, open(ap, "w"), default=float)
    G12L.main([str(ap), "--out", str(tmp_path / "gen")])
    assert an["local_wording"].replace("singularity", "local feature") in (tmp_path / "gen" / "tml12L_local.tex").read_text()


def fake_12c():
    rows_tr, rows_inf = [], []
    for i, t in enumerate(TARGETS):
        r = 3.0 + i * 0.1
        rows_tr.append({"target": t, "eps": 1e-5, "phi_node": 384, "phi_K": 384, "phi_cost": 1e-3,
                        "per_base": {}, "rival": "cheb", "r": r, "sign": 1, "HC_B": {"r": 1.0, "sign": 0, "K": 300}})
        rows_inf.append({"target": t, "eps": 1e-5, "phi_node": 384, "phi_K": 384, "phi_cost": 5e-4,
                         "per_base": {}, "rival": "fourier", "r": 2 * r, "sign": 1})
    rows_tr.append({"target": "c_zz", "eps": 1e-5, "note": "phi_hat did not reach eps (excluded, no sign)"})
    hyp = {"HC-train": {"rows": rows_tr}, "HC-inf": {"rows": rows_inf}}
    hyp["HC-train"]["verdict"] = AN12C.verdict(rows_tr, 0.025)
    hyp["HC-inf"]["verdict"] = AN12C.verdict(rows_inf, 0.05)
    return {"eps_H": 1e-5, "n_classC": 12, "no_global_at_1e-5": 0, "hypotheses": hyp,
            "crossover": {"cheb": 64, "fourier": 128, "rbf": None}, "P_over_Kstar": {},
            "descriptive_other_eps": {"train": AN12C.verdict(rows_tr, 0.05), "inf": AN12C.verdict(rows_inf, 0.05)}}


def fake_times(path):
    with open(path, "w") as f:
        for m in ("phi_hat", "bspl3_s", "cheb_loop", "cheb_vec", "fourier", "rbf"):
            for K in (8, 64, 512):
                t = 1e-3 if m in ("phi_hat", "bspl3_s") else 1e-5 * K
                f.write(json.dumps({"method": m, "family": "T" if m == "phi_hat" else None, "K": K, "d_in": 1,
                                    "threads": 1, "prec": "f64", "valid": True, "fwd_med": t, "fb_med": 3 * t})
                        + "\n")
            f.write(json.dumps({"method": m, "family": None, "K": 8, "d_in": 1, "threads": 4, "prec": "f64",
                                "valid": True, "fwd_med": 9.0, "fb_med": 9.0}) + "\n")   # other mode: ignored


def test_gen_tml12c(tmp_path):
    an = fake_12c()
    ap = tmp_path / "analyse12c.json"
    json.dump(an, open(ap, "w"), default=float)
    times = tmp_path / "time12c.jsonl"
    fake_times(times)
    out = tmp_path / "gen"
    w = G12C.main([str(ap), "--times", str(times), "--out", str(out)])
    assert sorted(os.path.basename(x) for x in w) == ["tml12c_cost.tex", "tml12c_curves.tex"]
    tex = (out / "tml12c_cost.tex").read_text()
    assert an["hypotheses"]["HC-train"]["verdict"]["outcome"] in tex
    assert "single-thread CPU, float64, PyTorch eager" in tex
    assert "excluded$^{b}$" in tex              # excluded cell marked, rule in the note
    cv = G12C.load_curves(str(times))
    assert all(x[1] < 1 for m in cv for x in cv[m])        # the 4-thread record was filtered out
    assert "$K^*=64$" in (out / "tml12c_curves.tex").read_text()
    assert "no crossover on the measured grid for RBF" in (out / "tml12c_curves.tex").read_text()
    for col in ("Class", "W/L", "median $r$", "Outcome", r"$r$ (train)", r"$r$ (infer.)"):
        assert col in tex
    assert tex.count(r"\label{") == 2
    assert (out / "tml12c_curves.pdf").stat().st_size > 1000
    check_latex(tmp_path, [out / "tml12c_cost.tex", out / "tml12c_curves.tex"],
                figs=[out / "tml12c_curves.pdf"])


def test_fmt_num():
    G = G12.G
    assert G.fmt_num(None) == "--" and G.fmt_num(float("nan")) == "--"
    assert G.fmt_num(float("inf")) == r"$\infty$"
    assert G.fmt_num(2.68) == "2.7"
    assert G.fmt_num(384.0, 3) == "384"
    assert G.fmt_num(3.2e-6) == r"$3.2\cdot10^{-6}$"
