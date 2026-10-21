"""Scout A2 (exploratory): forecasting damped/seasonal series. Rule:
papers/grant-kan/paper-ml/results/scouts/scoutA2-rule.md (Scientific Agents project)."""
from __future__ import annotations
import os, sys
import numpy as np
import scipy.linalg as sl
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "T-ML-12", "scripts"))
from grant_bench import edges12 as E
import scout2_run as S2

GAMMA_GRID = list(S2.GAMMA_GRID)
H_PS = list(S2.H_PS)
EP_PAIRS = list(S2.EP_PAIRS)
ET_MUS = list(S2.ET_MUS)
PS = [9, 13, 17, 25, 33, 49]
FINE = np.geomspace(0.7, 1.4, 25)
MU_FINE = (0.5, 0.75, 1.0, 1.33, 2.0)
T = 1.0
N = 400


def pick_omega(c):
    base = 2 * np.pi * c
    for j in range(0, 60):
        for s in ((0,) if j == 0 else (j, -j)):
            w = base * (1 + 0.01 * s)
            if all(abs(w / g - 1) >= 0.05 for g in GAMMA_GRID):
                return float(w)
    raise RuntimeError(c)


OM = {"S1": pick_omega(5.5), "S2": pick_omega(9.0), "S3": pick_omega(5.5), "S4a": pick_omega(9.0),
      "S4b": pick_omega(2.7), "S5": pick_omega(5.5), "S6": pick_omega(7.0)}
SERIES = ("S1", "S2", "S3", "S4", "S5", "S6")


def signal(name, t, ph):
    t = np.asarray(t, float)
    if name == "S1": return 0.2 + np.exp(-1.3 * t) * np.sin(OM["S1"] * t + ph[0])
    if name == "S2": return 0.2 + np.exp(-0.6 * t) * np.sin(OM["S2"] * t + ph[0])
    if name == "S3": return 0.3 + 0.8 * t + np.sin(OM["S3"] * t + ph[0])
    if name == "S4": return np.sin(OM["S4a"] * t + ph[0]) + 0.5 * np.sin(OM["S4b"] * t + ph[1])
    if name == "S5": return 1 - np.exp(-1.7 * t) + 0.4 * np.sin(OM["S5"] * t + ph[0])
    if name == "S6": return 0.3 + np.sin(OM["S6"] * t + ph[0])
    raise KeyError(name)


def lam_abs(sh):
    return S2.lam_abs(sh)


def rmse(r):
    return float(np.sqrt(np.mean(np.square(r))))


def lsq(F, y):
    c = F.mean(axis=0); ym = float(y.mean())
    coef = sl.lstsq(F - c, y - ym, lapack_driver="gelsy")[0]
    return coef, c, ym


def piece(kind, sh, u):
    one = np.ones_like(u)
    if kind == "bspl":
        return np.stack([u ** i for i in range(int(sh.get("k", 3)) + 1)], axis=1)
    f = sh["family"]
    if f == "B": return np.stack([one, u, u * u], axis=1)
    if f == "T": g = sh["gamma"]; return np.stack([one, np.sin(g * u), np.cos(g * u)], axis=1)
    if f == "H": p = sh["p"]; return np.stack([one, np.sinh(p * u), np.cosh(p * u)], axis=1)
    if f == "EP": return np.stack([one, np.exp(sh["l1"] * u), np.exp(sh["l2"] * u)], axis=1)
    if f == "ET":
        m, g = sh["mu"], sh["gamma"]
        return np.stack([one, np.exp(-m * u) * np.cos(g * u), np.exp(-m * u) * np.sin(g * u)], axis=1)
    raise KeyError(f)


def ms_ok(sh, K, a, b, ect):
    h = (b - a) / (K - 2)
    if lam_abs(sh) * h > 2.0:
        return False
    if ect and sh["family"] == "ET" and sh["gamma"] * (b - a) >= np.pi:
        return False
    try:
        return E.ms_valid(E.spec("ms", K, a=a, b=b, **sh))
    except Exception:
        return False


class Fit:
    """Edge fitted by LSQ on [a, b]; t > b: spline kinds continue the last piece, others their formula."""
    def __init__(self, kind, sh, K, a, b, x, y):
        self.kind, self.sh, self.b = kind, sh, b
        self.s = E.spec(kind, K, a=a, b=b, **sh)
        self.m = lsq(E.features(self.s, x), y)
        self.cont = None
        if kind in ("ms", "bspl"):
            nint = (K - 2) if kind == "ms" else (K - int(sh.get("k", 3)))
            h = (b - a) / nint
            tl = np.linspace(b - h, b, 13)[1:-1]
            yl = self.inside(tl)
            Q = piece(kind, sh, tl - b)
            self.cont = np.linalg.lstsq(Q, yl, rcond=None)[0]

    def inside(self, t):
        coef, c, ym = self.m
        return (E.features(self.s, t) - c) @ coef + ym

    def __call__(self, t):
        t = np.asarray(t, float)
        if self.cont is not None:
            return piece(self.kind, self.sh, t - self.b) @ self.cont
        coef, c, ym = self.m
        return (E.features(self.s, t) - c) @ coef + ym
