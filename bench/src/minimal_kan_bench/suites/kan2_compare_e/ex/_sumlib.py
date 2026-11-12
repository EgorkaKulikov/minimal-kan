"""Summary helpers (former ex_sum_lib.py, ex_sum_ex1.py): A-4 outcomes (smaller is better, unreached = inf),
one-sided sign test, EX2 = EC5 row (E, N_tol, t_tol; A-4, EC4 recommendation, H-EC5) + descriptive
interpretability, EX1 H-EC1-RBF lines. Labels and formats verbatim."""
from __future__ import annotations

from ....common.formatting import binom_upper

import math

INF = math.inf
UNS = "not testable (sign)"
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
    w = sum(v(x) < v(y) for x, y in zip(a, b))
    n = w + sum(v(x) > v(y) for x, y in zip(a, b))
    return None if n < 5 else binom_upper(w, n)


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
    return UNS if p is None else "PARITY (sign p=%.3g)" % p


def i_col(rs, s, x, fl):
    def g(q, f):
        z = [f(r) for r in rs if r["variant"] == q and r.get("E")]
        return med(z) if z else math.nan
    a, b = (g(q, lambda r: r["e_theta_fit"]) for q in (s, x))
    ra, rb = (g(q, lambda r: r["e_theta_fit"] / r["E"]) for q in (s, x))
    return "descr. e_fit %.2g vs %.2g, e_fit/E %.2g vs %.2g%s" % (a, b, ra, rb, " (below resolution)" if max(a, b) <= fl else "")


def t_col(rs, s, x, tim, adam=3000):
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
    outs = {o for c in cells for kk, o in c.items() if kk not in ("spec", "X", "interp")}
    rec = ("incomplete (no data)" if "no data" in outs else "incomplete (%s)" % UNS if UNS in outs
           else outs.pop() if len(outs) == 1 else "depends on parameters")
    hb = [o for c in cells if c["spec"] == "spec_hat_n" and c["X"] == "B" for kk, o in c.items()
          if kk not in ("spec", "X", "interp")]
    h = "REFUTED" if any(o.startswith("LOSS") for o in hb) else "CONFIRMED" if hb and "WIN" in hb and all(
        o.startswith(("WIN", "PARITY")) for o in hb) else "not determined"
    return cells, rec, h, tl


def ex1_lines(cens):
    h, L = [c for c in cens if c["role"] == "hyp"], []
    ns = sum(c["outcome_strict"] != c.get("outcome_scan", c["outcome"]) for c in h)
    for c in h:
        if "sign" in c and c["outcome"] == "WIN" and c["sign"]["p"] is None:
            c["outcome"] = "not testable (<5 untied seeds)"
        elif "sign" in c and c["outcome"] == "WIN" and c["sign"]["p"] > .05:
            c["outcome"] = "A-4 (sign p=%.3g)" % c["sign"]["p"]
    cnt = {}
    for c in h:
        cnt[c["excl"] or c["outcome"]] = cnt.get(c["excl"] or c["outcome"], 0) + 1
    L.append("## EX1 H-EC1-RBF: hyp cells %d %s; strict!=A-28 %d; dense n %d; sign cells %d" % (
        len(h), cnt, ns, sum("dense" in c for c in h), sum("sign" in c for c in h)))
    dec = [c for c in h if not c["excl"] and c["outcome"] != "not_comparable" and not c["outcome"].startswith("not testable")]
    L.append("EX1 verdict: %s" % ("REFUTED" if any(c["outcome"] != "WIN" for c in dec) else "CONFIRMED" if dec
                                  else "not determined"))
    L += ["  %s %s %s N %s/%s -> %s" % (c["target"], c["spec"], c["metric"], c["N_s"], c["N_x"], c["outcome"])
          for c in h if not c["excl"] and c["outcome"] != "WIN"]
    return L, cnt
