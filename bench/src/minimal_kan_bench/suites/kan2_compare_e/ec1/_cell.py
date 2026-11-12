"""EC1 targets, levels, bases and one LSQ cell (former experiments/kan2/scripts/ec1_common.py + ec1_util.py:
target, grids_for, make, cell, resid; run_ec1.run_pair). Numerics verbatim, on minimal_kan.basis / .fit /
.baselines (the former kan2 competitors are minimal_kan.baselines.kan2_* with the same values)."""
from __future__ import annotations

import math

import numpy as np
import torch

from minimal_kan.baselines import kan2_chebyshev, kan2_cubic_bspline, kan2_fourier, kan2_rbf
from minimal_kan.basis import MinimalSplineBasis as MSB
from minimal_kan.basis import TExp, Trig
from minimal_kan.basis import grid as grids
from minimal_kan.fit import lsq

from . import _base as E
from ....common.ode_exact import es1_exact, problem

NMAX, AUX = 256, (64, 128)        # AUX: C, p for forced_unreached (p4 §5); not in N_tol
LEVELS = sorted({int(math.floor(v + 1e-9)) for v in np.geomspace(4, NMAX, 16)})
TD = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
TAU = {"E": (1e-2, 1e-4, 1e-6, 1e-8), "E_d1": TD, "E_d2": TD}
PARS = [("B", "B", 0.), ("spec", "spec", 0.), ("spec+0.05", "spec", .05), ("spec-0.05", "spec", -.05),
        ("spec_hat", "spec_hat", 0.), ("spec_hat_n", "spec_hat_n", 0.), ("CB3", "CB3", 0.), ("CHEB", "CHEB", 0.),
        ("RBF", "RBF", 0.), ("FOURIER", "FOURIER", 0.)]
KIND, DLT = {p[0]: p[1] for p in PARS}, {p[0]: p[2] for p in PARS}
OFF = {"B": 2, "spec": 2, "CB3": 3, "CHEB": 1, "RBF": 0}   # N = n + OFF; spec_hat: 2 + dim theta
INF = math.inf


def target(s):
    """'f2:EPS' (ES1, reflected TE(1/eps)) | 'ET:a,b' [0,4] | 'EP:p,q', 'TE:lam' [0,1] | 'es3a..d'."""
    kind, _, arg = s.partition(":")
    v = [float(x) for x in arg.split(",")] if arg else []
    if kind == "f2":
        eps, (u, du, f) = v[0], es1_exact("f2", v[0])
        mk = lambda th, x: lsq.Reflected(MSB(1 - torch.flip(x, [0]), TExp(float(th[0]))), 0., 1.)  # noqa: E731
        return dict(f=u, d1=du, d2=lambda t: (du(t) - f(t)) / eps, a=0., b=1., fam="TE", mk=mk,
                    th=np.array([1 / eps]), layers=[(max(0., 1 - 3 * eps * math.log(1 / eps)), 1.)])
    if kind in ("es3a", "es3c", "es3d"):   # A-28 (b): theta*, delta=+-0.05 only (no A-21 grid for H, T)
        P = problem(kind[-1], v[0] if v else 1e-2)
        th0 = np.array([P["prm"]["lam"]] if kind == "es3a" else [3. if kind == "es3c" else 1.])
        mk = (lambda th, x: E.basis_h(x, float(th[0]))) if kind == "es3a" else \
            (lambda th, x: MSB(x, Trig(float(th[0]))))
        return dict(f=P["u"], d1=P["du"], d2=P["d2u"], a=P["a"], b=P["b"], mk=mk, th=th0,
                    fam="H" if kind == "es3a" else "T", layers=P["layers"])
    if kind == "es3b":
        P = problem("b")
        T = dict(f=P["u"], d1=P["du"], d2=P["d2u"], a=P["a"], b=P["b"], fam="ET",
                 th=np.array([P["prm"]["alpha"], P["prm"]["beta"]]))
    else:
        a, b = (0., 4.) if kind == "ET" else (0., 1.)
        g = E.target(kind, v, a, b)
        T = dict(f=g["f"], d1=g["df"], d2=lambda t: E.phimat(kind, v, t, 2) @ g["al"], a=a, b=b,
                 fam=kind, th=np.array(v))
    fam = T["fam"]
    return dict(T, layers=[], mk=lambda th, x: MSB(x, E.FAM[fam](*map(float, th))))


def grids_for(T, M=1024, ML=512):
    """Fit: cell midpoints (M on [a,b], ML per layer). Test: ES1 grid (4001 + 1001 per layer)."""
    a, b = T["a"], T["b"]
    tf = np.unique(np.concatenate([a + (np.arange(M) + .5) * (b - a) / M] +
                                  [lo + (np.arange(ML) + .5) * (r - lo) / ML for lo, r in T["layers"]]))
    tt = np.sort(np.asarray(E.test_grid(a, b, T["layers"]), float))
    i = np.clip(np.searchsorted(tt, tf), 1, len(tt) - 1)
    d = np.minimum(abs(tf - tt[i - 1]), abs(tf - tt[i])).min()
    assert d > 1e-12, "fit grid coincides with test grid (min dist %g)" % d
    return tf, tt


def make(kind, L, T, th):
    """(basis, N, n) at level L rounded down to admissible; None below minimum (n >= 3)."""
    a, b = T["a"], T["b"]
    if kind in ("B", "spec", "spec_hat"):
        n = L - 2 - (len(T["th"]) if kind == "spec_hat" else 0)
        if n < 3:
            return None
        x = grids.uniform(n, a, b)
        return (E.basis_b(x) if kind == "B" else T["mk"](th, x)), L, n
    if kind == "CB3":
        return kan2_cubic_bspline(L - 3, a, b), L, L - 3
    if kind == "CHEB":
        return kan2_chebyshev(L - 1, a, b), L, L - 1
    if kind == "RBF":
        return kan2_rbf(L, a, b), L, L
    k = (L - 1) // 2
    return kan2_fourier(k, a, b), 2 * k + 1, k


def resid(B, tf, y):
    """Relative LSQ residual (loss of the A-21 search).  A failing fit raises; the search drops the candidate
    (value inf, as before) and records it (common.shape_search, CL-4)."""
    return lsq.fit_edge(B, tf, y)[1] / np.linalg.norm(y)


def cell(B, T, tf, tt):
    A = lsq.design(B, tf)
    s = np.linalg.svd(A, compute_uv=False)
    rk = int((s > s[0] * lsq._RCOND).sum())
    cond = float(s[0] / s[-1]) if s[-1] > 0 else math.inf
    c, _ = lsq.fit_edge(B, tf, T["f"](tf))
    r = dict(E=lsq.rel_l2(lsq.evaluate(B, c, tt), T["f"](tt))[0], cond=cond, rank_def=A.shape[1] - rk)
    for k in (1, 2):
        r["E_d%d" % k] = lsq.deriv_error(B, c, tt, T["d%d" % k](tt), k)[0]
    r["ill_cond"] = bool(cond > 1e12 or rk < A.shape[1])
    return r
