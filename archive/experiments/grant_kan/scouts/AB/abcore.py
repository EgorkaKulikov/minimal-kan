"""Scouts A+B (exploratory, not protocol). Rule: papers/grant-kan/paper-ml/results/scouts/scoutAB-rule.md"""
from __future__ import annotations
import os, sys
import numpy as np
import scipy.linalg as sl
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "T-ML-12", "scripts"))
from grant_bench import edges12 as E
import scout2_run as S2  # lattice, choose_omega (reused, read only)

GAMMA_GRID = S2.GAMMA_GRID
H_PS = S2.H_PS
EP_PAIRS = S2.EP_PAIRS
ET_MUS = S2.ET_MUS
STAGE2 = S2.STAGE2_MULT
LAM_H_MAX = 2.0

W1 = S2.choose_omega(10.0)   # ~5
W2 = S2.choose_omega(24.0)   # ~12

def tgt(name, t):
    t = np.asarray(t, float)
    if name == "A1": return 0.3 + np.sin(W1 * t + 0.3)
    if name == "A2": return 0.3 + np.sin(W2 * t + 0.3)
    if name == "A3": return 0.2 + np.exp(-0.7 * t) * np.sin(W1 * t + 0.3)
    if name == "A4": return 0.4 * t + np.sin(W1 * t + 0.3)
    if name == "A5": return 0.5 + np.exp(-1.37 * t) - 0.6 * np.exp(0.83 * t)
    if name == "A6": return 0.3 * t * t + 0.5 * np.cos(W1 * t)
    raise KeyError(name)

def tgt2(name, X):
    if name == "B7": return np.sin(W1 * X[:, 0] + 0.3) + np.exp(-1.37 * X[:, 1])
    if name == "B8": return 0.4 * X[:, 0] + np.exp(-0.7 * X[:, 1]) * np.sin(W1 * X[:, 1] + 0.3)
    raise KeyError(name)

def lam_abs(sh):
    return S2.lam_abs(sh)

def ms_stage1(L):
    """scout-2 stage-1 lattice; ET restricted to gamma*L < pi (SCOUT-RULES)."""
    c = [{"family": "B"}]
    c += [{"family": "T", "gamma": g} for g in GAMMA_GRID]
    c += [{"family": "H", "p": p} for p in H_PS]
    c += [{"family": "EP", "l1": a, "l2": b} for a, b in EP_PAIRS]
    c += [{"family": "ET", "mu": m, "gamma": g} for m in ET_MUS for g in GAMMA_GRID if g * L < np.pi]
    return c

def ms_stage2(sh):
    out = [sh]
    f = sh["family"]
    if f in ("T", "ET"):
        out += [{**sh, "gamma": sh["gamma"] * m} for m in STAGE2]
    elif f == "H":
        out += [{**sh, "p": sh["p"] * m} for m in STAGE2]
    elif f == "EP":
        out += [{**sh, "l1": sh["l1"] * m} for m in STAGE2] + [{**sh, "l2": sh["l2"] * m} for m in STAGE2]
    return out

def ms_ok(sh, K, a, b):
    h = (b - a) / (K - 2)
    if lam_abs(sh) * h > LAM_H_MAX:
        return False
    if sh["family"] == "ET" and sh["gamma"] * (b - a) >= np.pi:
        return False
    try:
        return E.ms_valid(E.spec("ms", K, a=a, b=b, **sh))
    except Exception:
        return False

def base_cands(kind, L):
    if kind == "bspl3": return "bspl", [{"k": 3}]
    if kind == "cheb": return "cheb", [{}]
    if kind == "fourier_ext": return "fourier", [{"period": L * p} for p in (2.0, 2.5)]
    if kind == "fourier_per": return "fourier", [{"period": L * p} for p in (1.0, 1.05, 1.1, 1.17, 1.25)]
    if kind == "rbf": return "rbf", [{"width_ratio": w} for w in (0.5, 1.0, 2.0)]
    if kind == "ms_B": return "ms", [{"family": "B"}]
    raise KeyError(kind)

def lsq(F, y):
    c = F.mean(axis=0); ym = float(y.mean())
    coef = sl.lstsq(F - c, y - ym, lapack_driver="gelsy")[0]
    return coef, c, ym

def predict(F, model):
    coef, c, ym = model
    return (F - c) @ coef + ym

def rmse(r):
    return float(np.sqrt(np.mean(np.square(r))))


def piece_space(kind, sh, u):
    """Columns spanning the piece space at local variable u = t - b (shift-invariant spaces)."""
    if kind == "bspl":
        return np.stack([u ** i for i in range(4)], axis=1)
    f = sh["family"]
    one = np.ones_like(u)
    if f == "B":  return np.stack([one, u, u * u], axis=1)
    if f == "T":  g = sh["gamma"]; return np.stack([one, np.sin(g * u), np.cos(g * u)], axis=1)
    if f == "H":  p = sh["p"]; return np.stack([one, np.sinh(p * u), np.cosh(p * u)], axis=1)
    if f == "EP": return np.stack([one, np.exp(sh["l1"] * u), np.exp(sh["l2"] * u)], axis=1)
    if f == "ET":
        m, g = sh["mu"], sh["gamma"]
        return np.stack([one, np.exp(-m * u) * np.cos(g * u), np.exp(-m * u) * np.sin(g * u)], axis=1)
    raise KeyError(f)


class Fitted:
    """A fitted 1-D edge g(t) on [a,b]; evaluates inside by its features and outside
    (t > b) by continuing the last piece (spline kinds) or the formula (global kinds)."""
    def __init__(self, kind, sh, K, a, b, x, y):
        self.kind, self.sh, self.K, self.a, self.b = kind, sh, K, a, b
        self.s = E.spec(kind, K, a=a, b=b, **sh)
        self.model = lsq(E.features(self.s, x), y)
        self.cont = None
        if kind in ("ms", "bspl"):
            h = (b - a) / ((K - 2) if kind == "ms" else (K - 3))
            tl = np.linspace(b - h, b, 11)[1:-1]
            yl = predict(E.features(self.s, tl), self.model)
            Q = piece_space(kind, sh, tl - b)
            cf, *_ = np.linalg.lstsq(Q, yl, rcond=None)
            res = float(np.max(np.abs(Q @ cf - yl)))
            self.cont = cf
            self.cont_res = res / max(1.0, float(np.max(np.abs(yl))))

    def __call__(self, t):
        t = np.asarray(t, float)
        out = np.empty_like(t)
        inn = t <= self.b + 1e-15
        if inn.any():
            out[inn] = predict(E.features(self.s, np.clip(t[inn], self.a, self.b)), self.model)
        if (~inn).any():
            to = t[~inn]
            if self.cont is not None:
                out[~inn] = piece_space(self.kind, self.sh, to - self.b) @ self.cont
            else:
                out[~inn] = predict(E.features(self.s, to), self.model)
        return out


def fit_select_fwd(method, K, a, b, x, y, split, x_eval_fn):
    """Forward validation: fit on [a, split], score extrapolation on (split, b]; choose shape;
    refit on [a, b]. Returns (Fitted on [a,b], chosen shape, n_candidates)."""
    if method == "ms":
        stage = lambda c, aa, bb: [s for s in c if ms_ok(s, K, aa, bb)]
        kind = "ms"
    else:
        kind, cands = base_cands(method, b - a)
    mfit = x <= split; mval = x > split

    def score(cands):
        best = None; n = 0
        for sh in cands:
            if kind == "ms" and not ms_ok(sh, K, a, split):
                continue
            try:
                f = Fitted(kind, sh, K, a, split, x[mfit], y[mfit])
                e = rmse(f(x[mval]) - y[mval])
            except Exception:
                continue
            n += 1
            if np.isfinite(e) and (best is None or e < best[0]):
                best = (e, sh)
        return best, n

    if method == "ms":
        b1, n1 = score(ms_stage1(split - a))
        if b1 is None:
            return None
        b2, n2 = score(ms_stage2(b1[1]))
        best, n = (b2 if b2 is not None else b1), n1 + n2
    else:
        best, n = score(cands)
        if best is None:
            return None
    sh = best[1]
    if kind == "ms" and not ms_ok(sh, K, a, b):
        return None
    return Fitted(kind, sh, K, a, b, x, y), sh, n, best[0]
