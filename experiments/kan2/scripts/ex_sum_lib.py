# -*- coding: utf-8 -*-
"""summarize_ex helpers: A-4 outcomes (smaller is better, unreached = inf), one-sided sign test, EX2 = EC5 row with
three measured columns (E, N_tol, t_tol; A-4, EC4 recommendation, H-EC5) + descriptive interpretability (A-47 N2)."""
import math
INF = math.inf
UNS = "not testable (sign)"   # sign test not executable (<5 untied seeds): no outcome, not PARITY (p4)
SPEC, RIV = ("spec_hat_n", "spec+0.05", "spec-0.05"), ("B", "CB3", "CHEB", "RBFw")


def v(x):
    return INF if x is None or (isinstance(x, float) and math.isnan(x)) else x


def a4(s, x):
    s, x = v(s), v(x)
    if s == INF and x == INF:
        return "n/c"
    r = INF if s == 0 else x / s
    return "WIN" if r >= 2 else "LOSS" if r <= .5 else "PARITY"


def sign(a, b):
    """one-sided: a < b per pair; ties dropped; <5 untied -> untestable (None)."""
    w = sum(v(x) < v(y) for x, y in zip(a, b))
    n = w + sum(v(x) > v(y) for x, y in zip(a, b))
    return None if n < 5 else sum(math.comb(n, k) for k in range(w, n + 1)) / 2 ** n


def med(z):
    z = sorted(v(x) for x in z)
    return z[(len(z) - 1) // 2] if z else None


def e_col(rs, s, x):
    a, b = ({r["seed"]: r["E"] for r in rs if r["variant"] == q} for q in (s, x))
    k = sorted(set(a) & set(b))
    o = a4(med(a.values()), med(b.values()))
    p = sign([a[i] for i in k], [b[i] for i in k]) if o == "WIN" else sign([b[i] for i in k], [a[i] for i in k])
    if o in ("PARITY", "n/c") or (p is not None and p <= .05):
        return o
    return UNS if p is None else "PARITY (sign p=%.3g)" % p              # p>0.05 -> PARITY; untestable -> UNS


def i_col(rs, s, x, fl):
    """A-47 N2: descriptive only (no A-4, no hypothesis): lower medians of e_theta^fit and of e_theta^fit/E; the target
    lies in ET, so e_theta^fit follows E (ratio ~0.02-0.03 on the probe): not an independent quantity. fl: resolution."""
    def g(q, f):
        z = [f(r) for r in rs if r["variant"] == q and r.get("E")]
        return med(z) if z else math.nan
    a, b = (g(q, lambda r: r["e_theta_fit"]) for q in (s, x))
    ra, rb = (g(q, lambda r: r["e_theta_fit"] / r["E"]) for q in (s, x))
    return "descr. e_fit %.2g vs %.2g, e_fit/E %.2g vs %.2g%s" % (a, b, ra, rb, " (below resolution)" if max(a, b) <= fl else "")


def t_col(rs, s, x, tim, adam=3000):
    """A-45 B1: tau(s,x) = 2 max(med E_tr s, med E_tr x); per seed first checkpoint with E<=tau -> s_adam t_A + k_L t_L;
    lower median; one side unreached (median inf) -> n/c (reachability), both -> n/c (nobody reached)."""
    if not tim or s not in tim or x not in tim:
        return "no data", None
    tau = 2 * max(med(r["E"] for r in rs if r["variant"] == q) for q in (s, x))
    if not math.isfinite(tau):
        return "n/c (failures)", tau

    def tt(q):
        T = tim[q]
        c = [next((c for c in r.get("checkpoints", []) if c[2] <= tau), None) for r in rs if r["variant"] == q]
        return med(None if z is None else z[1] * T["med_t_adam"] if z[0] == "adam" else
                   adam * T["med_t_adam"] + z[1] * T["med_t_lbfgs"] for z in c)
    a, b = tt(s), tt(x)
    return ("n/c (nobody reached)" if a == INF and b == INF else "n/c (reachability)" if INF in (a, b) else a4(a, b)), tau


def ex2_row(doc, rs, tim):
    tl, fl = {}, 10 * doc.get("e_fit_exact", 0.)
    nt, cells = doc.get("N_tol", {}), []
    for s in SPEC:
        for x in RIV:
            if not any(r["variant"] == s for r in rs) or not any(r["variant"] == x for r in rs):
                continue
            to, tl[s + "/" + x] = t_col(rs, s, x, tim)
            c = dict(spec=s, X=x, E=e_col(rs, s, x), interp=i_col(rs, s, x, fl), t_tol=to)
            for k in ("E@0.0001", "E@1e-06"):
                c["N_tol " + k] = a4(nt[s][k][0], nt[x][k][0]) if s in nt and x in nt else "no data"
            cells.append(c)
    outs = {o for c in cells for kk, o in c.items() if kk not in ("spec", "X", "interp")}  # A-47 N2: interp descriptive
    rec = ("incomplete (no data)" if "no data" in outs else "incomplete (%s)" % UNS if UNS in outs else outs.pop() if len(outs) == 1 else "depends on parameters")
    hb = [o for c in cells if c["spec"] == "spec_hat_n" and c["X"] == "B" for kk, o in c.items() if kk not in ("spec", "X", "interp")]
    h = "REFUTED" if any(o.startswith("LOSS") for o in hb) else "CONFIRMED" if hb and "WIN" in hb and all(
        o.startswith(("WIN", "PARITY")) for o in hb) else "not determined"
    return cells, rec, h, tl
