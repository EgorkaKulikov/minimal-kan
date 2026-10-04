"""EQ1 summary: data loading and helpers (plan 5, 10/A-18, 11/A-19)."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, math, statistics as st
from pathlib import Path
R = _P.RAW
RN = ("coef", "theta", "interp", "schoenberg")
NV = RN[1:] + ("nodes",)
ld = lambda p: json.loads((R / p).read_text())
RD = ld("EQ1-a-rankdef.json")
RANKS = RD["ranks"]   # [generator, n, K, rank_G, N] for every part-a cell
DEF = {tuple(x[:3]) for x in RANKS if x[3] < x[4]}
ck = lambda r: (r["generator"], r["n"], r["K"])
A0 = [r for n in (5, 10, 20) for r in ld(f"EQ1-a-n{n}.json")["runs"]]
A = [r for r in A0 if ck(r) not in DEF]   # A-19: rank G = N cells (H-Q1)
AD = RD["runs"]                           # A-19: rank G < N cells, rerun, dist vs c_R
B = ld("EQ1-b.json")["runs"]
C = [r for n in (5, 10, 20) for r in ld(f"EQ1-c-n{n}.json")["runs"]]
for r in A + AD + B + C:
    r.update(V=r["variant"], lm=r.get("lambda_max"), S=r.get("stop_reason"), dn=r.get("delta_nod"))
f = lambda x: f"{x:.2e}"
fr = lambda xs: f"{sum(xs)}/{len(xs)}"
base = lambda rs: [r for r in rs if not r.get("budget_doubled") and r.get("eta_factor", .9) == .9]
CK = "generator target n K sigma noise_seed optimizer init_mode init_seed".split()


def mm(xs):
    xs = [x for x in xs if x is not None]
    return f"med {f(st.median(xs))} [{f(min(xs))},{f(max(xs))}] n={len(xs)}" if xs else "n=0"


def cells(rs, lab):
    D = {}
    for r in rs:
        if lab(r) is not None:
            D.setdefault(tuple(r.get(k) for k in CK), {})[lab(r)] = r
    return D


def sign(D, a, b):
    """Sign test on E over cells containing both labels; '2nd better' = E(b) < E(a)."""
    w = l = t = 0
    for c in D.values():
        if a in c and b in c:
            x, y = c[a]["E"], c[b]["E"]
            t, w, l = (t + 1, w, l) if abs(x - y) <= 1e-12 * max(x, y) else (t, w + (y < x), l + (y > x))
    m = w + l
    p = min(1., 2 * sum(math.comb(m, i) for i in range(min(w, l) + 1)) / 2 ** m) if m else 1.
    return f"2nd better {w}, worse {l}, ties {t}, p={p:.1e}"


def hq4_budget(o, rs0):
    """H-Q4 (mode A) and budget blocks of the summary."""
    o("== H-Q4 (mode A, a+c)")
    m4 = [r for r in rs0 if r["init_mode"] == "A"]
    for v in NV:
        rs = [r for r in m4 if r["V"] == v]
        o(v, "d_rel", mm([r["d_rel"] for r in rs]), "| delta", mm([r["dn"] for r in rs]))
    th = [r for r in m4 if r["V"] == "theta" and (r["sigma"] > 0 or (r["target"], r["generator"]) != ("f1", "T2"))]
    o("  theta d_rel>1e-8 :", fr([r["d_rel"] > 1e-8 for r in th]))
    o("  schoenberg delta>1e-8:", fr([r["dn"] > 1e-8 for r in m4 if r["V"] == "schoenberg"]))
    for v in ("theta", "schoenberg"):
        o(f"  {v} delta:", *(f"n={n} {mm([r['dn'] for r in m4 if r['V'] == v and r['n'] == n])}" for n in (5, 10, 20)))
    o("== budget")
    for nm, rs in (("a", A), ("c", C)):
        nr = [r for r in rs if r.get("not_reached")]
        o(f"  {nm}: not_reached {len(nr)}", *(f"{k}:{sum(r['V'] == k for r in nr)}" for k in RN))
        for t in ("random", "not_reached"):
            d = [r for r in rs if r.get("doubled_for") == t]
            o(f"  {nm}: doubled {t} {len(d)}, dist<=1e-6: {fr([r['dist'] <= 1e-6 for r in d])}")


FLOOR = 1e-13   # noise_floor of reproducibility notes; ml-rule 7: E/E_lsq undefined below it (M-1)


def ratio_floor(rs):
    """M-1: E/E_lsq over records with E_lsq >= FLOOR; the rest is an identity check, ratio not computed."""
    ok = [r["E"] / r["E_lsq"] for r in rs if r["E_lsq"] >= FLOOR]
    lo = [r for r in rs if r["E_lsq"] < FLOOR]
    grp = sorted({(r["generator"], r["target"], r["sigma"]) for r in lo})
    mx = f(max(r["E_lsq"] for r in lo)) if lo else "-"
    return f"{mm(ok)} | excluded E_lsq<{FLOOR:g}: {len(lo)} {grp} max E_lsq {mx}"
