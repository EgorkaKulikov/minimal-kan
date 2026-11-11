"""A-37 cross-check of lambda identifiability from the collocation residual only (former
experiments/kan2/scripts/xcheck_vika.py, xcheck_vika_p2.py; output raw/xcheck-vika.txt).

Part A: f2 eps=1e-2, TE reflected, lam*=100, uniform n in {8,16,32}; collocation mid / x04 / q2 / q4.
Part B: z' = -lr z + q on [0,1], z = exp(-lr t)+sin(2t), TE unreflected, IC row; lr in {10, 100};
points mid / 0mid / q2 / q4. J(lam) = min_c ||R c - y||^2, norms unit (ES4 rows) / raw.
"""
from __future__ import annotations

import math

import numpy as np

from minimal_kan.basis import MinimalSplineBasis, TExp
from minimal_kan.fit import lsq

from ..ode_e import _common as C
from . import _core as E
from . import _es4 as L

VERD = "non-ident: median_grid J<1e-16; ident: |lam_hat/lam*-1|<0.05; else shifted"
FR = {"mid": [.5], "x04": [.4], "q2": [.25, .75], "q4": [.125, .375, .625, .875]}
NS = (8, 16, 32)
SCH = {"A": ("mid", "x04", "q2", "q4"), "B": ("mid", "0mid", "q2", "q4")}
HEAD_A = f"# xcheck_vika.py part A: f2 eps=0.01, TE reflected, {VERD}"
HEAD_B = "# xcheck_vika_p2.py part B: z'=-lr z+q, z=exp(-lr t)+sin(2t), [0,1], TE unreflected, IC row"


def cpts(x, sch):
    x = C.np_(x)
    lo, h = x[:-1], np.diff(x)
    if sch == "0mid":
        return np.concatenate([[x[0]], lo + .5 * h])
    return np.sort(np.concatenate([lo + s * h for s in FR[sch]]))


def Jfun(B, cp, ops, rhs, bc, norm):
    A = sum(a * lsq.design(B, cp, k) for a, k in ops)
    r = np.broadcast_to(np.asarray(rhs(cp), float), (len(cp),))
    Ab = np.stack([lsq.design(B, [t0], k)[0] for t0, k, _ in bc])
    vb = np.array([v for *_, v in bc], float)
    if norm == "unit":
        nr = np.linalg.norm(A, axis=1) * math.sqrt(len(cp))
        nb = np.linalg.norm(Ab, axis=1) / L.W_BC
    else:
        nr, nb = np.ones(len(cp)), np.ones(len(bc))
    R = np.vstack([A / nr[:, None], Ab / nb[:, None]])
    y = np.concatenate([r / nr, vb / nb])
    c = np.linalg.lstsq(R, y, rcond=1e-13)[0]
    return float(np.sum((R @ c - y) ** 2)), R.shape


def scan(mk, cp, ops, rhs, bc, norm, grid, lt):
    J = lambda th: Jfun(mk(float(th[0])), cp, ops, rhs, bc, norm)[0]  # noqa: E731
    sh = Jfun(mk(lt), cp, ops, rhs, bc, norm)[1]
    V = np.array([J([g]) for g in grid])
    th, jh, nev = E.ST.search(J, "TE", (grid,), E.feasible)
    d = dict(rows=sh[0], ncoef=sh[1], lam_grid=float(grid[np.argmin(V)]), Jmin_grid=float(V.min()),
             Jmax_grid=float(V.max()), med=float(np.median(V)), f0=float(np.mean(V < 1e-16)),
             lJmax=float(grid[np.argmax(V)]), lam_hat=float(th[0]), J_hat=float(jh), J_true=J([lt]), nev=nev)
    d["verdict"] = ("non-ident" if d["med"] < 1e-16 else
                    "ident" if abs(d["lam_hat"] / lt - 1) < .05 else "shifted")
    return d


def fmt(tag, n, sch, norm, lt, d):
    return (f"{tag} n={n:2d} sch={sch:4s} norm={norm:4s} rows={d['rows']:3d} ncoef={d['ncoef']:3d} "
            f"lam*={lt:g} lam_hat={d['lam_hat']:.6g} lam_grid={d['lam_grid']:.4g} J_hat={d['J_hat']:.6e} "
            f"J*={d['J_true']:.6e} ratio={d['J_hat'] / d['J_true']:.6f} Jmin_g={d['Jmin_grid']:.3e} "
            f"Jmax_g={d['Jmax_grid']:.3e} at={d['lJmax']:.4g} med={d['med']:.2e} f0={d['f0']:.2f} "
            f"nev={d['nev']} -> {d['verdict']}")


def memo(f):
    c = {}

    def g(lam):
        if lam not in c:
            c[lam] = f(lam)
        return c[lam]
    return g


def sanity():
    P = L.prob("f2", 1e-2)
    ops = [(1.0, 1), (-1e-2, 2)]
    j0 = Jfun(P["mk"](np.array([100.0])), P["cp"], ops, P["f"], P["bc"], "unit")[0]
    j1 = L.vp(P, np.array([100.0]), None, 0)[0]
    return f"# sanity n=32 q2 unit: Jfun(lam*)={j0:.6e} es4_lib.vp(lam*)={j1:.6e}"


def run(part, n, sch, norm, lr):
    """One line of xcheck-vika.txt (without the timing suffix)."""
    x = C.grid("uniform", n)
    if part == "A":
        P = L.prob("f2", 1e-2)
        ops, rhs, bc, grid = [(1.0, 1), (-1e-2, 2)], P["f"], P["bc"], np.geomspace(10, 1e4, 40)
        mk = memo(lambda lam: C.basis("TE", x, {"lam": lam}))
    else:
        rhs = lambda t: 2 * np.cos(2 * t) + lr * np.sin(2 * t)  # noqa: E731
        ops, bc, grid = [(lr, 0), (1.0, 1)], [(0., 0, 1.0)], np.geomspace(lr / 10, 100 * lr, 40)
        mk = memo(lambda lam: MinimalSplineBasis(x, TExp(lam)))
    d = scan(mk, cpts(x, sch), ops, rhs, bc, norm, grid, lr)
    return fmt(part, n, sch, norm, lr, d), d


def combos():
    for n in NS:
        for s in SCH["A"]:
            for nm in ("unit", "raw"):
                yield "A", n, s, nm, 100.0
    for lr in (10.0, 100.0):
        for n in NS:
            for s in SCH["B"]:
                for nm in ("unit", "raw"):
                    yield "B", n, s, nm, lr
