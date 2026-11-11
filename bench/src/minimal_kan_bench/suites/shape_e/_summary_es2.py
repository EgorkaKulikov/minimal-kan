"""ES2 part of the former summaries (summarize_es24.es2, es24_boundary_stats, es24_extra_stats ES2 part);
the text is produced line by line exactly as the former print() calls did."""
from __future__ import annotations

from collections import Counter as Cn
from collections import defaultdict

import numpy as np


class Out(list):
    def p(self, *a):
        self.append(" ".join(str(x) for x in a))


F = lambda x: "-" if x is None else f"{x:.2e}"  # noqa: E731
md = lambda v: float(np.median(v)) if len(v) else None  # noqa: E731
et = lambda r: max(r["e_th"])  # noqa: E731
mE = lambda R, f: md([f(r) for r in R if f(r) < .5])  # noqa: E731
N = lambda R, f: sum(map(f, R))  # noqa: E731
rc = lambda R, m: N(R, lambda r: r[m]["recovered"])  # noqa: E731
a4 = lambda f, e: "n/a" if None in (f, e) or min(f, e) < 1e-13 else (  # noqa: E731
    "WIN" if f / e >= 2 else "LOSS" if f / e <= .5 else "PARITY")
SV = ("stlsq_grid", "stlsq_oracle")
st = lambda r: r["stlsq"] if "stlsq_grid" in r["stlsq"] else {"stlsq_grid": r["stlsq"]}  # noqa: E731


def es2(R, o):
    G, out = defaultdict(list), Cn()
    for r in R:
        G[(r["fam"], tuple(r["th_true"]), r["n"], r["K"], r["sigma"])].append(r)
    o.p("== ES2: rec, medians (E_test<0.5), f=A-17, STLSQ g|o c/r cls T")
    for k, X in sorted(G.items()):
        ou = X[0].get("in_proven_region") is False
        out[k[:3]] += ou * len(X)
        s = f"{k[0]}{k[1]} n={k[2]} K={k[3]} s={k[4]}{' [OUT]' * ou}"
        for m in ("s2b", "dir"):
            ok = [r for r in X if r[m]["E_test"] < .5]
            s += f" |{m} rec={rc(X, m)} eth={F(md([et(r) for r in ok]))}" + "".join(
                f" {q}={F(md([r[m][q] for r in ok]))}" for q in ("e_al", "E_test", "E_d1")) + f" f={len(X) - len(ok)}"
        Y = [st(r) for r in X if "stlsq" in r]
        for g, v in [(g, v) for g in SV for v in ("coarse", "refined") if Y and g in Y[0]]:
            Z = [y[g] for y in Y]
            s += (f" |{g[6]}{v[0]} cls={N(Z, lambda x: x[v]['cls_ok'])} T={md([x[v]['n_terms'] for x in Z])}"
                  f" Et={F(mE(Z, lambda x: x[v]['E_test']))} f={N(Z, lambda x: x[v]['E_test'] >= .5)}")
        o.p(s)
    o.p("== ES2 OUT records:", {f"{a}{b} n={c}": v for (a, b, c), v in out.items() if v})
    sel = sorted(k for k in G if k[2] == 4 and k[3] >= 200 and k[4] <= .02)
    tg, bad = sorted({k[:2] for k in sel}), Cn()
    o.p("== H-ES2 n=4 K>=200 s<=0.02: rec per (K,s)")
    res = {"targets": len(tg), "slice_cells": len(sel)}
    for t in tg:
        ks = [k for k in sel if k[:2] == t]
        rw = {m: [rc(G[k], m) for k in ks] for m in ("s2b", "dir")}
        bad.update(m for m in rw if min(rw[m]) < 4)
        o.p(f"  {t[0]}{t[1]} {[k[3:] for k in ks]} {rw}")
    for m in ("s2b", "dir"):
        res[f"H-ES2_{m}"] = "REF" if bad[m] >= 2 else "ok"
        o.p(f"  {m}: targets <4/5: {bad[m]}/{len(tg)} -> {res[f'H-ES2_{m}']}")
    Md = lambda k, m: mE(G[k], lambda r: r[m]["E_test"])  # noqa: E731
    sd = dict(Cn(a4(Md(k, "dir"), Md(k, "s2b")) for k in sel))
    res["s2b_vs_dir"] = sd
    o.p("  s2b vs dir (E_test):", sd)
    for g, v in [(g, v) for g in SV for v in ("coarse", "refined")]:
        if not all("stlsq" in r and g in st(r) for k in sel for r in G[k]):
            continue
        c = Cn(a4(Md(k, "dir"), mE(G[k], lambda r: st(r)[g][v]["E_test"])) for k in sel)
        cl = sum(N(G[k], lambda r: st(r)[g][v]["cls_ok"]) < rc(G[k], "dir") for k in sel)
        nc, nr = sum(N(G[k], lambda r: st(r)[g][v]["cls_ok"]) for k in sel), sum(len(G[k]) for k in sel)
        vd = ('REF' if c['WIN'] + c['PARITY'] or cl < len(sel) else 'ok') if g == SV[0] else None
        res[f"{g}-{v}"] = dict(outcomes=dict(c), cls_ok=nc, n=nr, cls_lt_rec=cl, verdict=vd)
        o.p(f"  {g}-{v} vs dir: {dict(c)}; cls_ok {nc}/{nr}; cls<rec(dir) in {cl}/{len(sel)}" + (
            f" -> {vd}" if g == SV[0] else " (oracle: upper bound, no verdict)"))
    o.p("== ES2 vs n (K>=200,s<=0.02): rec s2b/dir, eth")
    for t in tg:
        o.p(f"  {t[0]}{t[1]}", *(f"| n={n}: {rc(X, 's2b')}/{rc(X, 'dir')} of {len(X)} eth={F(md([et(r) for r in X]))}"
            for n in (4, 8, 16) for X in [[r for k in G if k[:3] == (*t, n) and k[3] >= 200 and k[4] <= .02
                                           for r in G[k]]]))
    return res


ENDS = {"ET": ((.1, 3.), (1., 12.)), "EP": ((.5, 60.), (.5, 60.)), "TE": ((.5, 5000.),)}
TOL = 1e-6
near = lambda x, a: abs(x - a) <= TOL * abs(a)  # noqa: E731
g_edge = lambda r: any(near(x, lo) or near(x, hi) for x, (lo, hi) in zip(r["th"], ENDS[r["fam"]]))  # noqa: E731
q_edge = lambda r: r["fam"] == "EP" and near(r["th"][1], 1.15 * r["th"][0])  # noqa: E731
a_edge = lambda r: g_edge(r) or q_edge(r)  # noqa: E731
tgt = lambda r: f"{r['fam']}{tuple(r['th_true'])}"  # noqa: E731
F3 = lambda x: "-" if x is None else f"{x:.3g}"  # noqa: E731


def boundary(R, o):
    """Former es24_boundary_stats.py (share of theta_hat on the search-box boundary)."""
    o.p(f"== ES2 records: {len(R)}; tol {TOL} rel; grid ends {ENDS}")
    o.p("== by fam x sigma: grid-edge / q=1.15p-edge / any-edge of N")
    for f in ("EP", "ET", "TE"):
        for s in sorted({r["sigma"] for r in R}):
            X = [r for r in R if r["fam"] == f and r["sigma"] == s]
            o.p(f"  {f} s={s}: grid {sum(map(g_edge, X))} q {sum(map(q_edge, X))} any {sum(map(a_edge, X))} / {len(X)}")
    o.p("== by target x sigma, any-edge/N at n=4 | n=8 | n=16 (all K)")
    T = sorted({tgt(r) for r in R})
    for t in T:
        for s in sorted({r["sigma"] for r in R}):
            cells = []
            for n in (4, 8, 16):
                X = [r for r in R if tgt(r) == t and r["sigma"] == s and r["n"] == n]
                cells.append(f"n={n}: {sum(map(a_edge, X))}/{len(X)}")
            o.p(f"  {t} s={s}: " + " | ".join(cells))
    o.p("== sec5 slice (K>=200, s<=0.02): any-edge/N; rec s2b/dir; med max e_th all | interior only")
    sel = {}
    for t in T:
        cells, ok = [], True
        for n in (4, 8, 16):
            X = [r for r in R if tgt(r) == t and r["n"] == n and r["K"] >= 200 and r["sigma"] <= .02]
            Ed = sum(map(a_edge, X))
            ok &= Ed <= .1 * len(X)
            Ii = [et(r) for r in X if not a_edge(r)]
            c = lambda m, X=X: sum(r[m]["recovered"] for r in X)  # noqa: E731
            cells.append(f"n={n}: edge {Ed}/{len(X)} rec {c('s2b')}/{c('dir')} med {F3(md([et(r) for r in X]))}"
                         f" | {F3(md(Ii))}")
        sel[t] = ok
        o.p(f"  {t} " + " ; ".join(cells))
    o.p("== targets with any-edge share <=10% at every n in sec5 slice:", [t for t in T if sel[t]])
    o.p("== by n (all K, sigma): any-edge/N")
    res = {}
    for n in (4, 8, 16):
        X = [r for r in R if r["n"] == n]
        res[str(n)] = [sum(map(a_edge, X)), len(X)]
        o.p(f"  n={n}: any {res[str(n)][0]} / {len(X)}")
    return {"any_edge_by_n": res}


def _rate(o, sel, key):
    G = defaultdict(list)
    for r in sel:
        G[key(r)].append(r)
    out = {}
    for k in sorted(G, key=str):
        X = G[k]
        c = lambda m, X=X: sum(r[m]["recovered"] for r in X)  # noqa: E731
        f = lambda m, X=X: sum(r[m]["E_test"] >= .5 for r in X)  # noqa: E731
        out[str(k)] = dict(n=len(X), rec_s2b=c("s2b"), rec_dir=c("dir"), a17_s2b=f("s2b"), a17_dir=f("dir"))
        o.p(f"  {k}: rec s2b {c('s2b')}/{len(X)} dir {c('dir')}/{len(X)}; A-17 s2b {f('s2b')} dir {f('dir')}")
    return out


def extra_es2(R, o):
    """ES2 part of the former es24_extra_stats.py."""
    reg = lambda r: "OUT" if r.get("in_proven_region") is False else "IN"  # noqa: E731
    o.p(f"== ES2 records: {len(R)}")
    o.p("== recovered by sigma (all records)")
    res = {"recovered_by_sigma": _rate(o, R, lambda r: r["sigma"])}
    o.p("== recovered by K (all records)")
    _rate(o, R, lambda r: r["K"])
    o.p("== recovered by n (all records)")
    _rate(o, R, lambda r: r["n"])
    o.p("== ET by (target, n, region)")
    _rate(o, [r for r in R if r["fam"] == "ET"], lambda r: (tgt(r), r["n"], reg(r)))
    o.p("== ET by (region, sigma)")
    _rate(o, [r for r in R if r["fam"] == "ET"], lambda r: (reg(r), r["sigma"]))
    o.p("== search_ok (ES2) by sigma; not-ok split by max e_th<1e-8; crit_hat/crit_true")
    for s in sorted({r["sigma"] for r in R}):
        X = [r for r in R if r["sigma"] == s]
        B = [r for r in X if not r["search_ok"]]
        q = [r["crit_hat"] / r["crit_true"] for r in B if r["crit_true"] > 0]
        o.p(f"  s={s}: search_ok {len(X) - len(B)}/{len(X)}; not-ok with e_th<1e-8 {sum(et(r) < 1e-8 for r in B)}/{len(B)}"
            f"; not-ok med crit_hat={F(md([r['crit_hat'] for r in B]))} med crit_true={F(md([r['crit_true'] for r in B]))}"
            f" ratio med={F(md(q))} max={F(max(q) if q else None)}")
    S = [r for r in R if "stlsq" in r]
    o.p(f"== STLSQ records: {len(S)} (n={sorted({r['n'] for r in S})})")
    for g in ("stlsq_grid", "stlsq_oracle"):
        for v in ("coarse", "refined"):
            for lab, f in (("s=0", lambda r: r["sigma"] == 0), ("s>0", lambda r: r["sigma"] > 0)):
                X = [r["stlsq"][g][v] for r in S if f(r)]
                T = np.array([x["n_terms"] for x in X])
                q = np.percentile(T, [0, 25, 50, 75, 100]).tolist()
                o.p(f"  {g}-{v} {lab}: N={len(X)} n_terms min/q25/med/q75/max={q} T<=3: {int((T <= 3).sum())}"
                    f" cls_ok={sum(x['cls_ok'] for x in X)}")
    c = Cn((tgt(r), r["sigma"]) for r in S if r["stlsq"]["stlsq_oracle"]["refined"]["cls_ok"])
    o.p("  oracle-refined cls_ok by (target, sigma):", dict(sorted(c.items(), key=str)))
    return res
