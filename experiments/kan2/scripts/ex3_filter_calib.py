# -*- coding: utf-8 -*-
"""EX3 filter-level calibration (A-45 M5): synthetic exact networks (sepE: A, Q_K^t; comp: A, P2) with smooth relative
edge noise scaled (bisection) to network E ~ 1e-2 and ~1e-3 on the 201x201 grid, 5 noise seeds; and x-detuning
f -> sin(2(1+delta)x), delta=+-0.05. D^ext = min over the families of ex3_ext_lib. -> raw/probe/EX3-filter-calib.txt"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import math, sys
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
from ex3_ext_lib import FAM, TH, Dfam, x, t, f, g     # noqa: E402
ex, sn, cs = np.exp, np.sin, np.cos
a, c, K, mu = .8, .6, .3, .7
U = lambda z: (c * z + K / z) / 2                     # noqa: E731
V = lambda z: (K / z - c * z) / 2                     # noqa: E731
A2, B2 = math.sqrt(mu) * np.eye(2), .5 * np.array([[0, 1], [1, 0]]) / math.sqrt(mu)


def nets(fx):
    """structure -> (edges [q][p] on 201 pts, output F(edges) on the grid)."""
    out = lambda h: (lambda E: h(sum(E[0][0][:, None] * 0 + E[q][0][:, None] + E[q][1][None, :] for q in [0])))  # noqa
    pp, qq = ex(-fx), ex(-g)
    return {("sepE", "A"): ([[fx, g]], lambda E: ex(-(E[0][0][:, None] + E[0][1][None, :]))),
            ("sepE", "QKt"): ([[a * pp, U(qq)], [a * pp, V(qq)]], lambda E: (
                (E[0][0][:, None] + E[0][1][None, :]) ** 2 - (E[1][0][:, None] + E[1][1][None, :]) ** 2) / (2 * a * c) - K / (2 * a)),
            ("comp", "A"): ([[fx, g]], lambda E: sn(E[0][0][:, None] + E[0][1][None, :])),
            ("comp", "P2"): ([[A2[0, j] * sn(fx) + A2[1, j] * cs(fx), B2[0, j] * sn(g) + B2[1, j] * cs(g)] for j in range(2)],
                             lambda E: sum((E[j][0][:, None] + E[j][1][None, :]) ** 2 for j in range(2)) - mu - 1 / (4 * mu))}


def noisy(Ed, eps, rng):
    s = np.linspace(0, 1, 201)
    o = []
    for row in Ed:
        o.append([e + eps * np.std(e) * sum(rng.normal() / k * cs(k * np.pi * s + rng.uniform(0, 6.3)) for k in (1, 2, 3, 4))
                  for e in row])
    return o


def Dext(tg, Ed):
    arr = np.array([[np.asarray(e, float) for e in row] for row in Ed])
    return min(Dfam(arr, Sf) for Sf in FAM[tg].values())


L = ["# EX3 filter calibration (A-45 M5); theta_D=%g; smooth relative edge noise, 5 seeds; E on 201x201" % TH]
N0 = nets(f)
for (tg, nm), (Ed, F) in N0.items():
    F0, row = F(Ed), []
    for target in (1e-2, 1e-3):
        Ds, Es = [], []
        for sd in range(5):
            lo, hi = 1e-6, 10.
            for _ in range(40):
                mid = math.sqrt(lo * hi)
                En = np.linalg.norm(F(noisy(Ed, mid, np.random.default_rng(sd))) - F0) / np.linalg.norm(F0)
                lo, hi = (mid, hi) if En < target else (lo, mid)
            Ex = noisy(Ed, lo, np.random.default_rng(sd))
            Es.append(np.linalg.norm(F(Ex) - F0) / np.linalg.norm(F0))
            Ds.append(Dext(tg, Ex))
        row.append("E~%g: D^ext med %.1e max %.1e (E %.1e..%.1e)" % (target, np.median(Ds), max(Ds), min(Es), max(Es)))
    L.append(f"{tg} {nm}: " + "; ".join(row))
for dl in (.05, -.05):
    for (tg, nm), (Ed, F) in nets(np.sin(2 * (1 + dl) * x)).items():
        E = np.linalg.norm(F(Ed) - N0[(tg, nm)][1](N0[(tg, nm)][0])) / np.linalg.norm(N0[(tg, nm)][1](N0[(tg, nm)][0]))
        L.append(f"x-detune delta={dl:+.2f} {tg} {nm}: D^ext {Dext(tg, Ed):.2e} (network E vs exact target {E:.1e})")
(_P.RAW / "probe/EX3-filter-calib.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
