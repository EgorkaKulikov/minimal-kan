"""Compare phi_hat (old frames) vs phi_hat (stable frames) in scouts L and L2; other methods reused.
Output: LS/compare.json and a printed summary. Medians over final seeds, as in analyseL / analyseL2."""
import json
import math
import re
from collections import defaultdict

import numpy as np

GLOBAL = ("cheb", "fourier", "fourier_per")
LOCAL = ("B", "bspl3")
OTHERS = ("B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")
MET = ("rmse", "rmse_out0.1")


def load(path, method_rename=None):
    med = defaultdict(list)
    chosen = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        m = r["method"]
        if method_rename and m in method_rename:
            m = method_rename[m]
        med[(r["target"], r["omega"], r["noise"], m, r["P_budget"])].append(r)
        chosen[(r["target"], r["omega"], m, r["P_budget"])] = r["chosen"]
    tab = {k: {mm: float(np.median([x[mm] for x in v])) for mm in MET} for k, v in med.items()}
    return tab, chosen


def tparam(s):
    m = re.search(r"family=T,gamma=([0-9.eE+-]+)", s)
    return float(m.group(1)) if m else None


def is_true(target, omega, desc):
    if target == "A2":
        g = tparam(desc[0])
        return g is not None and abs(g / 8.526 - 1) <= 0.15 and "family=B" in desc[1]
    if target in ("T1", "T2", "T3", "T5"):
        g = tparam(desc[0])
        return g is not None and abs(g / omega - 1) <= 0.15
    return None


def peps(tab, key3, m, eps, Ps):
    for P in Ps:
        v = tab.get(key3 + (m, P))
        if v and v["rmse_out0.1"] <= eps:
            return P
    return math.inf


def summarize(raw_old, raw_new):
    old, ch_old = load(raw_old)
    new, ch_new = load(raw_new, method_rename={"phi_hat": "phi_stable"})
    tab = dict(old)
    tab.update(new)
    ch_new = {(a, b, "phi_hat", d): v for (a, b, c, d), v in ch_new.items()}
    keys3 = sorted({k[:3] for k in old})
    res = {}
    for k3 in keys3:
        Ps = sorted({k[4] for k in tab if k[:3] == k3})
        Pmax = Ps[-1]
        r = {}
        for metric in MET:
            g = lambda m: tab.get(k3 + (m, Pmax), {}).get(metric, math.nan)
            ms_o, ms_n = g("phi_hat"), g("phi_stable")
            bglob = min(g(m) for m in GLOBAL)
            r[metric] = {"ms_old": ms_o, "ms_stable": ms_n, "best_global": bglob,
                         "B3": g("bspl3"), "B2": g("B"),
                         "glob_over_ms_old": bglob / ms_o, "glob_over_ms_new": bglob / ms_n,
                         "B3_over_ms_old": g("bspl3") / ms_o, "B3_over_ms_new": g("bspl3") / ms_n,
                         "B2_over_ms_old": g("B") / ms_o, "B2_over_ms_new": g("B") / ms_n}
        if not k3[2]:
            r["Peps1e-5"] = {m: peps(tab, k3, m, 1e-5, Ps) for m in ("phi_hat", "phi_stable") + OTHERS}
        res["|".join(map(str, k3))] = r
    sel = defaultdict(lambda: [0, 0, 0, 0])
    for (tg, w, m, P), d in ch_old.items():
        if m != "phi_hat":
            continue
        t = is_true(tg, w, d)
        dn = ch_new.get((tg, w, "phi_hat", P))
        if t is None or dn is None:
            continue
        tn = is_true(tg, w, dn)
        s = sel[f"{tg}|{w}"]
        s[0] += int(t); s[1] += 1; s[2] += int(tn); s[3] += 1
    return res, {k: f"{v[0]}/{v[1]} -> {v[2]}/{v[3]}" for k, v in sorted(sel.items())}


def fmt(x):
    if isinstance(x, float):
        return "inf" if x == math.inf else f"{x:.2g}"
    return str(x)


def main():
    out = {}
    for name, ro, rn in (("L", "../L/raw/L.jsonl", "../L/raw/L_stable.jsonl"),
                         ("L2", "../L2/raw/L2.jsonl", "../L2/raw/L2_stable.jsonl")):
        res, sel = summarize(ro, rn)
        out[name] = {"cells": res, "selection_true": sel}
        print(f"== {name}: rmse_out0.1 at Pmax; key target|omega|noise; ratios >1 favour ms")
        for k, r in res.items():
            m = r["rmse_out0.1"]
            print(f"{k:22s} ms {fmt(m['ms_old']):>7}->{fmt(m['ms_stable']):>7} | glob/ms {fmt(m['glob_over_ms_old']):>6}->{fmt(m['glob_over_ms_new']):>6} | "
                  f"B3/ms {fmt(m['B3_over_ms_old']):>6}->{fmt(m['B3_over_ms_new']):>6} | B2/ms {fmt(m['B2_over_ms_old']):>6}->{fmt(m['B2_over_ms_new']):>6}")
            if "Peps1e-5" in r:
                p = r["Peps1e-5"]
                print(f"{'':22s}   P_eps(1e-5 out): ms {fmt(p['phi_hat'])}->{fmt(p['phi_stable'])}  B2 {fmt(p['B'])} B3 {fmt(p['bspl3'])} glob {fmt(min(p[m] for m in GLOBAL))}")
        print("true-family selection (old -> stable):")
        for k, v in sel.items():
            print("  ", k, v)
    json.dump(out, open("compare.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
