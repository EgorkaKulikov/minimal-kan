"""ES5 summary on records in the stored raw format -> text of raw/ES5-summary.txt + verdicts.

``parts``: list of (file stem, records) of the training parts in the former sorted-glob order;
``det``: records of ES5-deterministic.json.  The rules (paired-ratio median, sign test k(n), refusal
E >= 0.5, machine floor 1e-13) are those of the frozen plan ES5-p2 s.3 / p3 s.5-6, unchanged.
"""
from __future__ import annotations

import math

import numpy as np

KN = {6: 6, 7: 7, 8: 8, 9: 9, 10: 9}
H2 = [("P1", 1.), ("P1", 2.), ("P1", 3.), ("P2", 1.), ("P2", 2.), ("P2", 4.), ("P4", 8.)]
CE = {("P1", 1.): .120, ("P2", 1.): .18943, ("P3", .1): .390, ("P3", .05): .414, ("P3", .02): .428}
PRE = [(("P1", 2.), .72), (("P1", 3.), .842), (("P2", 2.), 1.), (("P2", 4.), 1.), (("P4", 2.), .917),
       (("P4", 8.), .917), (("P4", 32.), .917)]
DET_VAR = {"A3-spec": "spec-i0", "A3-B": "B-i0", "A1": "A1d"}


def f(x):
    return "-" if x is None else "%.3g" % x


def med(x):
    x = sorted(x)
    n = len(x)
    return None if n == 0 else x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2


def compare(t, r):
    """Paired outcome of t (tested) vs r (reference): (outcome, n, median r/t, wins t, wins r, refusals)."""
    x, wt, wr, rf = [], 0, 0, 0
    for s in sorted(set(t) & set(r)):
        a, b = t[s], r[s]
        if a >= .5 or b >= .5:
            rf += 1
            continue
        if a < 1e-13 and b < 1e-13:
            continue
        x.append(math.inf if a < 1e-13 else 0. if b < 1e-13 else b / a)
        wt += a < b
        wr += b < a
    n, m = len(x), med(x)
    o = "UNDET" if n < 6 else "WIN" if m >= 2 and wt >= KN[n] else "LOSS" if m <= .5 and wr >= KN[n] else "PARITY"
    return o, n, m, wt, wr, rf


class _Sum:
    """Output lines O, all records A, verdicts out; G / V select stored values (as the former closures)."""

    def __init__(self):
        self.O, self.A, self.out = [], [], {}

    def P(self, *a):
        self.O.append(" ".join(map(str, a)))

    def G(self, c, v, b="x1", q="E"):
        return {r["seed"]: r[q] for r in self.A if r["task"] == c[0] and float(r["param"]) == c[1]
                and r["variant"] == v and (r["budget"] or "x1") == b}

    def V(self, c, v, q="E"):
        return next(iter(self.G(c, v, q=q).values()), None)


def _integrity(S, parts, det):
    P = S.P
    P("## 1 integrity: part n_rec n_seeds status nonfinite dup step_calls adam_steps budget")
    for stem, rs in parts:
        S.A += rs
        st, nf, ks = {}, 0, []
        T = [r for r in rs if r["variant"] != "A1"]
        for r in rs:
            st[r["status"]] = st.get(r["status"], 0) + 1
            ks.append((r["variant"], r["seed"]))
            nf += sum(1 for q in ("E", "E_inf", "E_dx", "E_dy") if r[q] is not None and not math.isfinite(r[q]))
        P(stem, len(rs), len({r["seed"] for r in rs} - {None}), st, nf, len(ks) - len(set(ks)),
          sorted({r["n_step_calls"] for r in T}), sorted({r["adam_steps"] for r in T}),
          sorted({str(r["budget"]) for r in rs}))
    D = [dict(r, variant=DET_VAR[r["arch"]], budget="x1") for r in det]
    P("deterministic n_rec=%d status=%s" % (len(D), sorted({r["status"] for r in D})))
    S.A += D
    return D


def _h1(S, D):
    P, V = S.P, S.V
    P("## 2 H-ES5.1 spec(i) no training: cfg E E_inf | spec(i)+train: E_init E (observation)")
    mx = 0
    for r in D:
        if r["variant"] == "spec-i0":
            c = (r["task"], float(r["param"]))
            mx = max(mx, r["E_inf"])
            P(c, f(r["E"]), f(r["E_inf"]), "|", f(V(c, "spec-i", "E_init")), f(V(c, "spec-i")))
    S.out["H-ES5.1"] = {"max_E_inf": mx, "verdict": "CONFIRMED" if mx <= 1e-12 else "REFUTED"}
    P("max E_inf=%s; H-ES5.1 (E_inf<=1e-12, 12 cfg):" % f(mx), S.out["H-ES5.1"]["verdict"])


def _h2(S):
    P, G, V = S.P, S.G, S.V
    P("## 3 H-ES5.2 spec vs B: cfg medS medB outcome n med(EB/Es) wS wB k(n) refusal_pairs REF | EBi med(EB/EBi) medS/EBi")
    dt, ref, bad, cells = 0, False, False, {}
    for c in H2:
        s, b = G(c, "spec"), G(c, "B")
        o, n, m, wt, wr, rf = compare(s, b)
        mS, mB = med(s.values()), med(b.values())
        Ebi = min(V(c, "B-i0"), V(c, "B-i"))
        RS, RB = mS >= .5, mB >= .5
        P(c, f(mS), f(mB), o, n, f(m), wt, wr, KN.get(n, "-"), rf, "REF(spec)" * RS + "REF(B)" * RB, "|", f(Ebi),
          f(med([x / Ebi for x in b.values()])), f(mS / Ebi))
        cells["%s %g" % c] = {"medS": mS, "medB": mB, "outcome": o, "n": n, "med_ratio": m, "wins_spec": wt,
                              "wins_B": wr}
        ref |= RS
        if o != "UNDET" and not RB:
            dt += 1
            bad |= o != "WIN"
    v2 = "REFUTED" if bad or ref else "CONFIRMED" if dt >= 3 else "UNDETERMINED"
    S.out["H-ES5.2"] = {"determined": dt, "verdict": v2, "cells": cells}
    P("H-ES5.2 determined=%d verdict:" % dt, v2)


def _h3(S):
    P, G, V = S.P, S.G, S.V
    P("## 4 H-ES5.3 A1 vs spec: cfg E_A1 ceiling medS outcome n med(Es/EA1) wA1 wS refusal_pairs")
    bad = los = 0
    cells = {}
    for c, ce in CE.items():
        s, a = G(c, "spec"), V(c, "A1d")
        o, n, m, wt, wr, rf = compare({k: a for k in s}, s)
        mS = med(s.values())
        P(c, f(a), ce, f(mS), o, n, f(m), wt, wr, rf, "REF(spec)" * (mS >= .5))
        cells["%s %g" % c] = {"E_A1": a, "medS": mS, "outcome": o, "med_ratio": m}
        los += o == "LOSS"
        bad += o in ("WIN", "PARITY") or mS >= .5
    v3 = "REFUTED" if bad else "CONFIRMED" if los == 5 else "UNDETERMINED"
    S.out["H-ES5.3"] = {"verdict": v3, "cells": cells}
    P("H-ES5.3 verdict:", v3)
    for c, ce in PRE:
        P(c, "predetermined by ceiling", ce, "E_A1=%s" % f(V(c, "A1d")))


def _descriptive(S):
    P, G = S.P, S.G
    VS = ["spec", "B", "cub", "mlp", "spec-i", "B-i", "B-i0", "A1d"]
    P("## 5 P3 medians E (no verdict):", " ".join(VS))
    for e in (.1, .05, .02):
        c = ("P3", e)
        P(c, *[f(med(G(c, v).values())) for v in VS])
    TR = H2 + [("P3", .1), ("P3", .05), ("P3", .02)]
    P("## 6 E q25/q50/q75; oor_v = n cells oor_frac>0.01; cub_oor = med/max oor_frac")
    for c in TR:
        L = [c] + [v + "=" + "/".join(f(x) for x in np.percentile(list(G(c, v).values()), [25, 50, 75]))
                   for v in ("spec", "B", "cub", "mlp")]
        L += ["oor_" + v + "=%d" % sum(x > .01 for x in G(c, v, q="oor_frac").values()) for v in ("spec", "B", "cub")]
        o = list(G(c, "cub", q="oor_frac").values())
        P(*L, "cub_oor=%s/%s" % (f(med(o)), f(max(o))))
    P("## 6b derivative medians E_dx/E_dy (E_dy = u_y or u_t)")
    for c in TR:
        P(c, *[v + "=" + f(med(G(c, v, q="E_dx").values())) + "/" + f(med(G(c, v, q="E_dy").values()))
               for v in ("spec", "B", "cub", "mlp")])


def _budget(S):
    P, G, V = S.P, S.G, S.V
    P("## 7 budget x1 vs x2: cfg variant med1 med2 med1/med2 ref_cells1 ref_cells2 | outcomes [spec vs B, cub, mlp; A1 vs spec]")
    S.out["budget"] = {}
    for c in [("P1", 1.), ("P2", 1.)]:
        ok, oo = True, []
        for v in ("spec", "B", "cub", "mlp"):
            e1, e2 = G(c, v).values(), G(c, v, "x2").values()
            m1, m2 = med(e1), med(e2)
            r1, r2 = sum(x >= .5 for x in e1), sum(x >= .5 for x in e2)
            ok &= .5 < m1 / m2 < 2 and r1 == r2
            P(c, v, f(m1), f(m2), f(m1 / m2), r1, r2)
        for b in ("x1", "x2"):
            s = G(c, "spec", b)
            oc = [compare(s, G(c, v, b))[0] for v in ("B", "cub", "mlp")] + [compare({k: V(c, "A1d") for k in s}, s)[0]]
            oo.append(oc)
            P(c, b, oc, "med(EB/Es)=%s" % f(compare(s, G(c, "B", b))[2]))
        ok &= oo[0] == oo[1]
        P(c, "budget-independent:", ok)
        S.out["budget"]["%s %g" % c] = {"x1": oo[0], "x2": oo[1], "budget_independent": bool(ok)}


def summarise(parts, det):
    S = _Sum()
    D = _integrity(S, parts, det)
    _h1(S, D)
    _h2(S)
    _h3(S)
    _descriptive(S)
    _budget(S)
    return "\n".join(S.O) + "\n", S.out
