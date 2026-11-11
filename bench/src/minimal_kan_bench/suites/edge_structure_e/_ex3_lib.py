"""EX3 (= EC3y) measure (former ex3_ext_lib.py + ex3_rule.py; plan EX-p5/-p6, A-41, A-43, A-46): grids
(201 points per input), extended families (P_K only by x), plan families {A, Q, P}, d_S, dead-edge rule,
aliens (ii), calibration (i)/(i'); cell status under a filter and the verdict H-EC3y."""
from __future__ import annotations

import math

import numpy as np

x = np.linspace(0, math.pi, 201)
t = np.linspace(0, 1, 201)
f, g = np.sin(2 * x), np.exp(-4 * t)
TH = 1e-2
INF = 5 * TH
ex, sn, cs = np.exp, np.sin, np.cos
FAM = {"sepE": {"A": {0: [f], 1: [g]}, "Q": {0: [ex(-f)], 1: [ex(-g)]},
                "QKt": {0: [ex(-f)], 1: [ex(-g), ex(g)]}, "QKx": {0: [ex(-f), ex(f)], 1: [ex(-g)]}},
       "comp": {"A": {0: [f], 1: [g]}, "P": {0: [sn(f), cs(f)], 1: [sn(g), cs(g)]},
                "PK": {0: [sn(f), cs(f), 1 / cs(f)]}}}
PX = {0: [sn(f), cs(f)]}
PLAN = {("sepE", "221"): ["A", "Q"], ("sepE", "241"): ["A", "Q"], ("comp", "221"): ["A"], ("comp", "241"): ["A", "Px"]}
AL = {0: {"x": x, "x2": x ** 2, "cosx": cs(x), "sin4x": sn(4 * x), "cos2x": cs(2 * x)},
      1: {"t": t, "t2": t ** 2, "sinpit": sn(np.pi * t), "cospit": cs(np.pi * t), "1/(1+t)": 1 / (1 + t),
          "e-2t": ex(-2 * t)}}
UNT, DSC = "not testable (<5 successful)", "descriptive (B)"
NOTE = "descriptive: filter noise level indistinguishable from theta_D (A-46)"


def d(phi, cols):
    phi = np.asarray(phi, float)
    den = np.linalg.norm(phi - phi.mean())
    A = np.column_stack([np.ones_like(phi)] + list(cols))
    return float(np.linalg.norm(phi - A @ np.linalg.lstsq(A, phi, rcond=None)[0]) / den)


def live(arr, p):
    return [e for e in arr[:, p, :] if np.all(np.isfinite(e)) and np.sqrt(np.mean((e - e.mean()) ** 2)) >= 1e-8]


def Dfam(arr, S):
    """max over inputs of S of min over live edges of d_S; all edges of an input dead => 1 (EC-p3)."""
    return max(min(d(e, c) for e in live(arr, p)) if live(arr, p) else 1.0 for p, c in S.items())


def Dall(arr, F):
    v = [min(d(e, S[p]) for S in F.values() if p in S) for p in (0, 1) for e in live(arr, p)]
    return max(v) if v else 1.0


def fams(tg):
    return dict(FAM[tg], Px=PX)


def alien(S):
    return min(d(v, c) for p, c in S.items() for v in AL[p].values())


def calib():
    L = ["## (i) exact members (max d over 5 random combos) and (ii) informativeness (min d over aliens)"]
    rng = np.random.default_rng(0)
    me = ms = 0.0
    for tg, F in FAM.items():
        for nm, S in F.items():
            for p, c in S.items():
                m = max(d(rng.normal() + sum(rng.normal() * u for u in c), c) for _ in range(5))
                me = max(me, m)
                al = {k: d(v, c) for k, v in AL[p].items()}
                k0 = min(al, key=al.get)
                L.append(f"{tg} {nm:3s} {'xt'[p]}: exact {m:.0e} {'OK' if m < 1e-12 else 'FAIL'}; alien min {al[k0]:.3f} "
                         f"({k0}) -> {'admitted' if al[k0] >= INF else 'NOT admitted'}")
    L.append("## (i') synthetic exact representations: D(family), D^ext_all over admitted families")
    a, c, K, mu, ph = .8, .6, .3, .7, .4
    pp, qq = ex(-f), ex(-g)

    def U(z, k):
        return (c * z + k / z) / 2

    def V(z, k):
        return (k / z - c * z) / 2
    R = np.array([[cs(ph), -sn(ph)], [sn(ph), cs(ph)]])
    A = math.sqrt(mu) * R
    B = .5 * np.array([[0, 1], [1, 0]]) @ np.linalg.inv(A).T
    SYN = {("sepE", "A"): [[.7 * f + .1, .7 * g], [-.3 * f + .2, -.3 * g]],
           ("sepE", "QKt"): [[a * pp, U(qq, K)], [a * pp, V(qq, K)]], ("sepE", "QKx"): [[U(pp, K), a * qq], [V(pp, K), a * qq]],
           ("comp", "A"): [[.7 * f, .7 * g], [-.4 * f + .1, -.4 * g]],
           ("comp", "P"): [[A[0, j] * sn(f) + A[1, j] * cs(f), B[0, j] * sn(g) + B[1, j] * cs(g)] for j in range(2)],
           ("comp", "PK"): [[U(cs(f), K), a * sn(g)], [V(cs(f), K), a * sn(g)], [a * sn(f), U(cs(g), 0)],
                            [a * sn(f), V(cs(g), 0)]]}
    for (tg, nm), arr in SYN.items():
        arr = np.array(arr)
        D = Dfam(arr, FAM[tg][nm])
        ms = max(ms, D)
        L.append(f"{tg} {nm}: D {D:.1e}; D^ext_all {Dall(arr, FAM[tg]):.1e}")
    return L, me, ms


def cell(key, rs, flag, q3):
    s = [c for c in rs if c[flag]]
    n = len(s)
    u = dict(n=len(rs), n_ok=n, txt="")
    if n:
        mx, tx = q3([c["Dext"] for c in s])
        md, td = q3([c["D"] for c in s])
        Ss = sorted({c["S"] for c in s})
        rat = min(alien(FAM[key[0]][k]) for k in Ss) / mx                 # A-43 (c): min over S* met
        u.update(Dext=mx, D=md, S={k: sum(c["S"] == k for c in s) for k in Ss}, ratio=rat,
                 txt=f" D^ext {tx}; D {td}; S* {dict((k, sum(c['S'] == k for c in s)) for k in Ss)}; ratio {rat:.1f}")
    if key[2] == "B":
        st = DSC
    elif n < 5:
        st = UNT
    elif u["Dext"] > TH:
        st = "REFUTES"
    elif u["Dext"] <= u["D"] / 3:
        st = "supports" if u["ratio"] >= 10 else "not informative (iii)"
    else:
        st = "not determined (between thresholds, A-43 a)"
    u["status"] = st
    return u


def combine(a, b, dext=None):
    """A-46: final status = status at E<=1e-3 (b); status at E<=1e-2 (a) only descriptive."""
    return b


def verdict(summ):
    ut = [k for k, u in summ.items() if u["status_final"] == UNT]
    st = [u["status_final"] for u in summ.values() if u["status_final"] not in (DSC, UNT)]
    H = ("REFUTED" if "REFUTES" in st else "CONFIRMED" if len(st) >= 2 and set(st) == {"supports"}
         else "not confirmed, not refuted")
    return H, ut, len(st)
