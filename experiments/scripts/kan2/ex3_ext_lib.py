# -*- coding: utf-8 -*-
"""EX3 (=EC3y) common part of ex3_extended.py: grids (201 pts/input, as --save-edges), families of plan EX-p5/-p6
(A-41: P_K only by x), plan families {A,Q,P} (EC-p3: P only x, only [2,4,1]), d_S, dead-edge rule, aliens (ii),
calibration (i)/(i') with the same rng and order as scripts/ex3_probe.py (lines = EX3-probe.txt L2-L22).
d_S projects onto span{1, S-space}: invariant to shift, sign and scale of an edge; min over the edges of an input:
invariant to neuron permutation."""
import math
import numpy as np
x = np.linspace(0, math.pi, 201); t = np.linspace(0, 1, 201); f, g = np.sin(2 * x), np.exp(-4 * t)
TH = 1e-2; INF = 5 * TH; ex, sn, cs = np.exp, np.sin, np.cos
FAM = {"sepE": {"A": {0: [f], 1: [g]}, "Q": {0: [ex(-f)], 1: [ex(-g)]},
                "QKt": {0: [ex(-f)], 1: [ex(-g), ex(g)]}, "QKx": {0: [ex(-f), ex(f)], 1: [ex(-g)]}},
       "comp": {"A": {0: [f], 1: [g]}, "P": {0: [sn(f), cs(f)], 1: [sn(g), cs(g)]},
                "PK": {0: [sn(f), cs(f), 1 / cs(f)]}}}
PX = {0: [sn(f), cs(f)]}
PLAN = {("sepE", "221"): ["A", "Q"], ("sepE", "241"): ["A", "Q"], ("comp", "221"): ["A"], ("comp", "241"): ["A", "Px"]}
AL = {0: {"x": x, "x2": x ** 2, "cosx": cs(x), "sin4x": sn(4 * x), "cos2x": cs(2 * x)},
      1: {"t": t, "t2": t ** 2, "sinpit": sn(np.pi * t), "cospit": cs(np.pi * t), "1/(1+t)": 1 / (1 + t), "e-2t": ex(-2 * t)}}


def d(phi, cols):
    phi = np.asarray(phi, float); den = np.linalg.norm(phi - phi.mean())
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
    rng = np.random.default_rng(0); me = ms = 0.0
    for tg, F in FAM.items():
        for nm, S in F.items():
            for p, c in S.items():
                m = max(d(rng.normal() + sum(rng.normal() * u for u in c), c) for _ in range(5)); me = max(me, m)
                al = {k: d(v, c) for k, v in AL[p].items()}; k0 = min(al, key=al.get)
                L.append(f"{tg} {nm:3s} {'xt'[p]}: exact {m:.0e} {'OK' if m < 1e-12 else 'FAIL'}; alien min {al[k0]:.3f} "
                         f"({k0}) -> {'admitted' if al[k0] >= INF else 'NOT admitted'}")
    L.append("## (i') synthetic exact representations: D(family), D^ext_all over admitted families")
    a, c, K, mu, ph = .8, .6, .3, .7, .4
    pp, qq = ex(-f), ex(-g); U = lambda z, k: (c * z + k / z) / 2; V = lambda z, k: (k / z - c * z) / 2
    R = np.array([[cs(ph), -sn(ph)], [sn(ph), cs(ph)]]); A = math.sqrt(mu) * R
    B = .5 * np.array([[0, 1], [1, 0]]) @ np.linalg.inv(A).T
    SYN = {("sepE", "A"): [[.7 * f + .1, .7 * g], [-.3 * f + .2, -.3 * g]],
           ("sepE", "QKt"): [[a * pp, U(qq, K)], [a * pp, V(qq, K)]], ("sepE", "QKx"): [[U(pp, K), a * qq], [V(pp, K), a * qq]],
           ("comp", "A"): [[.7 * f, .7 * g], [-.4 * f + .1, -.4 * g]],
           ("comp", "P"): [[A[0, j] * sn(f) + A[1, j] * cs(f), B[0, j] * sn(g) + B[1, j] * cs(g)] for j in range(2)],
           ("comp", "PK"): [[U(cs(f), K), a * sn(g)], [V(cs(f), K), a * sn(g)], [a * sn(f), U(cs(g), 0)], [a * sn(f), V(cs(g), 0)]]}
    for (tg, nm), arr in SYN.items():
        arr = np.array(arr); D = Dfam(arr, FAM[tg][nm]); ms = max(ms, D)
        L.append(f"{tg} {nm}: D {D:.1e}; D^ext_all {Dall(arr, FAM[tg]):.1e}")
    return L, me, ms
