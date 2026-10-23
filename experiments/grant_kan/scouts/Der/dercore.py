"""Scout Der (exploratory): accuracy of the input derivative of a fitted edge.
Rule: papers/grant-kan/paper-ml/results/scouts/scoutDer-rule.md (Scientific Agents project).
One edge g(x) on [-1, 1], least squares on function values; selection of (P, configuration) by
validation RMSE of f only (mode-L 10 + 6 configurations per P, common P grid); derivatives
analytic for every method (ms: closed formula via phi', MinimalSplineBasis.basis(t, deriv=1)).
"""
from __future__ import annotations

import functools
import math

import numpy as np
import torch

torch.set_num_threads(1)

from grant_bench import edges12 as E
from grant_bench import lattice12 as L
from grant_bench import modeL12_cfg as C
from minimal_spline_basis import MinimalSplineBasis

METHODS = ("phi_hat", "B", "bspl3", "cheb", "fourier_per", "fourier", "rbf")
P_GRID = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192)
NS = (256, 1024)
SIGMAS = (0.0, 1e-3, 1e-2)
SEEDS = (1, 2, 3, 4, 5)
N_TEST = 4001
BL = 0.9            # boundary layer |x| > BL

_DENSE = np.linspace(-1.0, 1.0, 20001)


def _raw(name, x):
    if name == "sin75":
        return np.sin(7.5 * x + 0.4), 7.5 * np.cos(7.5 * x + 0.4)
    if name == "sin132":
        return np.sin(13.2 * x + 0.4), 13.2 * np.cos(13.2 * x + 0.4)
    if name in ("damp", "dkink"):
        e = np.exp(-0.8 * x)
        s, c = np.sin(7.5 * x + 0.4), np.cos(7.5 * x + 0.4)
        f, d = e * s, e * (-0.8 * s + 7.5 * c)
        if name == "dkink":
            f = f + 0.5 * np.abs(x - 0.23)
            d = d + 0.5 * np.sign(x - 0.23)
        return f, d
    if name == "runge":
        f = 1.0 / (1.0 + 25.0 * x * x)
        return f, -50.0 * x * f * f
    if name == "poly5":
        return (0.6 * x**5 - x**3 + 0.4 * x**2 + 0.3 * x,
                3.0 * x**4 - 3.0 * x**2 + 0.8 * x + 0.3)
    raise ValueError(name)


TARGETS = ("sin75", "sin132", "damp", "dkink", "runge", "poly5")
SIG = {"sin75": [("harm", 7.5)], "sin132": [("harm", 13.2)],
       "damp": [("damped", 0.8, 7.5)], "dkink": [("damped", 0.8, 7.5)],
       "runge": [], "poly5": []}


@functools.lru_cache(maxsize=None)
def _scale(name):
    return 1.0 / float(np.max(np.abs(_raw(name, _DENSE)[0])))


def target(name, x):
    f, d = _raw(name, np.asarray(x, float))
    s = _scale(name)
    return s * f, s * d


def check_lattice():
    out = {}
    for t, sig in SIG.items():
        if sig:
            d, where = L.phi_hat_distance(sig)
            out[t] = (d, where)
            if d < L.MIN_REL_DIST:
                raise RuntimeError(f"target {t} within 5 % of the phi_hat lattice: {where}")
    return out


# ---------------------------------------------------------------- features and derivatives
@functools.lru_cache(maxsize=4096)
def _ms_basis(s):
    return MinimalSplineBasis(E.ms_config(s))


def _ms(s, t, deriv):
    b = _ms_basis(s)
    with torch.no_grad():
        return b.basis(torch.as_tensor(t, dtype=torch.float64), deriv=deriv).numpy()


def _bspl(s, t, deriv):
    from scipy.interpolate import BSpline
    k = int(s.params.get("k", 3))
    G = s.K - k
    h = (s.b - s.a) / G
    inner = np.linspace(s.a, s.b, G + 1)
    knots = np.concatenate([s.a - h * np.arange(k, 0, -1), inner, s.b + h * np.arange(1, k + 1)])
    tt = np.clip(t, s.a, s.b)
    if deriv == 0:
        return BSpline.design_matrix(tt, knots, k).toarray()
    spl = BSpline(knots, np.eye(s.K), k, extrapolate=False).derivative()
    return np.nan_to_num(spl(tt))


def _fourier(s, t, deriv):
    J = (s.K - 1) // 2
    period = float(s.params.get("period", 2.0 * (s.b - s.a)))
    w = (2.0 * np.pi / period) * np.arange(1, J + 1)
    u = (t - s.a)[:, None] * w[None, :]
    if deriv == 0:
        return np.hstack([np.ones((t.size, 1)), np.cos(u), np.sin(u)])
    return np.hstack([np.zeros((t.size, 1)), -w * np.sin(u), w * np.cos(u)])


def _cheb(s, t, deriv):
    x = (2.0 * t - s.a - s.b) / (s.b - s.a)
    T = [np.ones_like(x), x]
    for _ in range(2, s.K):
        T.append(2.0 * x * T[-1] - T[-2])
    if deriv == 0:
        return np.stack(T[: s.K], axis=1)
    U = [np.ones_like(x), 2.0 * x]
    for _ in range(2, s.K):
        U.append(2.0 * x * U[-1] - U[-2])
    D = [np.zeros_like(x)] + [n * U[n - 1] for n in range(1, s.K)]
    return np.stack(D, axis=1) * (2.0 / (s.b - s.a))


def _rbf(s, t, deriv):
    c = np.linspace(s.a, s.b, s.K)
    w = float(s.params.get("width_ratio", 1.0)) * (s.b - s.a) / (s.K - 1)
    r = (t[:, None] - c[None, :]) / w
    g = np.exp(-r * r)
    return g if deriv == 0 else (-2.0 * r / w) * g


_F = {"ms": _ms, "bspl": _bspl, "fourier": _fourier, "cheb": _cheb, "rbf": _rbf}


def feats(s, t, deriv=0):
    t = np.asarray(t, float).ravel()
    return _F[s.kind](s, t, deriv)


def lsq(s, x, y):
    F = feats(s, x)
    c = F.mean(axis=0)
    ym = float(y.mean())
    coef = np.linalg.lstsq(F - c, y - ym, rcond=None)[0]
    return coef, c, ym


def predict(s, fit, t, deriv=0):
    coef, c, ym = fit
    F = feats(s, t, deriv)
    return ym + (F - c) @ coef if deriv == 0 else F @ coef


# ---------------------------------------------------------------- selection and one cell
def _val(cfg, K, xtr, ytr, xva, yva):
    if not C.admissible(cfg, K):
        return None
    try:
        s = C.to_spec(cfg, K)
        fit = lsq(s, xtr, ytr)
        e = float(np.sqrt(np.mean((predict(s, fit, xva) - yva) ** 2)))
    except (np.linalg.LinAlgError, ValueError, RuntimeError, FloatingPointError):
        return None
    return e if math.isfinite(e) else None


def select(method, xtr, ytr, xva, yva):
    """Same P grid and the same 10 + 6 configurations per P for every method; criterion =
    validation RMSE of f (no derivative information)."""
    best = None
    for P in P_GRID:
        if P > 0.6 * xtr.size:
            break
        K = C.K_for_budget(method, P, 1)
        if K is None:
            continue
        b1 = None
        for cfg in C.stage1(method):
            v = _val(cfg, K, xtr, ytr, xva, yva)
            if v is not None and (b1 is None or v < b1[0]):
                b1 = (v, cfg)
        if b1 is None:
            continue
        cands = [b1]
        for cfg in C.stage2(method, b1[1]):
            v = _val(cfg, K, xtr, ytr, xva, yva)
            if v is not None:
                cands.append((v, cfg))
        v, cfg = min(cands, key=lambda z: z[0])
        if best is None or v < best[0]:
            best = (v, P, K, cfg)
    return best


def cell(name, n, sigma, seed, methods=METHODS):
    rng = np.random.default_rng(10007 * seed + 31 * n + int(round(1e4 * sigma)))
    x = rng.uniform(-1.0, 1.0, n)
    y = target(name, x)[0] + sigma * rng.standard_normal(n)
    perm = rng.permutation(n)
    ntr = int(round(0.8 * n))
    itr, iva = perm[:ntr], perm[ntr:]
    xt = np.linspace(-1.0, 1.0, N_TEST)
    ft, dt = target(name, xt)
    bl = np.abs(xt) > BL
    rows = []
    for m in methods:
        sel = select(m, x[itr], y[itr], x[iva], y[iva])
        base = {"target": name, "n": n, "sigma": sigma, "seed": seed, "method": m}
        if sel is None:
            rows.append(dict(base, status="no_admissible"))
            continue
        v, P, K, cfg = sel
        s = C.to_spec(cfg, K)
        fit = lsq(s, x, y)
        fp, dp = predict(s, fit, xt), predict(s, fit, xt, deriv=1)
        rows.append(dict(base, status="ok", P=P, K=K, cfg=C.describe(cfg), val=v,
                         f_rmse=float(np.sqrt(np.mean((fp - ft) ** 2))),
                         d_rmse=float(np.sqrt(np.mean((dp - dt) ** 2))),
                         d_rmse_bl=float(np.sqrt(np.mean((dp[bl] - dt[bl]) ** 2))),
                         d_rmse_in=float(np.sqrt(np.mean((dp[~bl] - dt[~bl]) ** 2))),
                         d_inf=float(np.max(np.abs(dp - dt)))))
    return rows
