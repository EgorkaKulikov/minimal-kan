"""A-21 shape-parameter search (former experiments/kan2/scripts/search_theta.py, verbatim numerics).

Coarse tensor grid in log-theta -> local minimization from the NSTART best discrete local minima of the
grid (filled up by the best remaining nodes) -> best value overall. 2-D: Nelder-Mead in log-theta,
initial simplex half a grid step per axis; 1-D: minimize_scalar(bounded) between the neighbouring
nodes. Local steps are confined to the grid box. quality(): diagnostic only.

A candidate whose loss raises or returns an invalid (nonfinite or negative) objective is dropped
(value inf) but never silently: the reason is appended to ``dropped`` (if given) and one RuntimeWarning
per successful search names the count and first error (CL-4).
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
from scipy.optimize import minimize, minimize_scalar

NSTART, XATOL, FATOL, MAXIT = 5, 1e-10, 1e-14, 400
# A-21 log-grid of the shape parameter per family (ES2/ES4, EC1, EX1/EX2), and the STLSQ dictionary refinement
GRID = {"ET": (np.geomspace(.1, 3, 12), np.geomspace(1, 12, 16)),   # 192 candidates
        "EP": (np.geomspace(.5, 60, 16),) * 2,                       # q>=1.15p: 120
        "TE": (np.geomspace(.5, 5000, 41),)}                         # 41
REF = ((0.25, 11), (0.05, 11))   # STLSQ dictionary refinement: theta_i*(1+w*linspace(-1,1,m))
CFG = dict(method="loggrid+local", nstart=NSTART, starts="best discrete local minima of grid", box="grid range",
           xatol=XATOL, fatol_rel=FATOL, maxiter=MAXIT,
           local={"1d": "minimize_scalar bounded between neighbour nodes",
                  "2d": "Nelder-Mead in log-theta, simplex half grid step"})


def starts(V):
    """Indices of the NSTART best discrete local minima of the value array V (inf = infeasible)."""
    loc = []
    for idx in itertools.product(*map(range, V.shape)):
        v = V[idx]
        if not np.isfinite(v):
            continue
        nb = []
        for i in range(V.ndim):
            for s in (-1, 1):
                j = list(idx)
                j[i] += s
                if 0 <= j[i] < V.shape[i]:
                    nb.append(V[tuple(j)])
        if all(v <= w for w in nb if np.isfinite(w)):
            loc.append(idx)
    loc.sort(key=lambda q: V[q])
    rest = [q for q in sorted(zip(*np.nonzero(np.isfinite(V))), key=lambda q: V[q]) if q not in loc]
    return [tuple(int(k) for k in q) for q in (loc + rest)[:NSTART]]


def search(loss, fam, grid, feasible, dropped=None):
    axes, nev = [np.log(np.asarray(v, float)) for v in grid], [0]
    errs = [] if dropped is None else dropped
    n0 = len(errs)
    lo, hi = np.array([a[0] for a in axes]), np.array([a[-1] for a in axes])

    def F(z):
        z = np.atleast_1d(np.asarray(z, float))
        th = np.exp(z)
        if np.any(z < lo - 1e-12) or np.any(z > hi + 1e-12) or not feasible(fam, th):
            return math.inf
        nev[0] += 1
        try:
            v = float(loss(th))
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"invalid objective value {v}; expected finite nonnegative loss")
        except Exception as ex:  # noqa: BLE001 -- candidate dropped, recorded below
            errs.append((tuple(float(t) for t in th), f"{type(ex).__name__}: {ex}"))
            v = math.inf
        return v

    V = np.full([len(a) for a in axes], math.inf)
    for idx in itertools.product(*map(range, V.shape)):
        V[idx] = F([a[i] for a, i in zip(axes, idx)])
    if not np.isfinite(V).any():
        raise RuntimeError("no finite candidate" + (f" ({errs[n0][1]})" if len(errs) > n0 else ""))
    d, best = len(axes), (math.inf, None)
    for idx in starts(V):
        z0, f0 = np.array([a[i] for a, i in zip(axes, idx)]), V[idx]
        if f0 < best[0]:
            best = (f0, z0)
        if d == 1:
            ax, i = axes[0], idx[0]
            r = minimize_scalar(F, bounds=(ax[max(i - 1, 0)], ax[min(i + 1, len(ax) - 1)]),
                                method="bounded", options=dict(xatol=XATOL, maxiter=MAXIT))
            z = np.array([float(r.x)])
        else:
            h = [.5 * (a[-1] - a[0]) / (len(a) - 1) for a in axes]
            sim = np.vstack([z0] + [z0 + h[i] * np.eye(d)[i] for i in range(d)])
            r = minimize(F, z0, method="Nelder-Mead", options=dict(
                initial_simplex=sim, xatol=XATOL, fatol=FATOL * (1 + abs(f0)), maxiter=MAXIT))
            z = np.asarray(r.x, float)
        f = F(z)
        if f < best[0]:
            best = (f, z)
    if len(errs) > n0:
        _report(errs[n0:], fam)
    return np.exp(best[1]), best[0], nev[0]


def _report(errs, fam):
    if errs:
        warnings.warn(f"shape search ({fam}): {len(errs)} candidate(s) dropped because the loss raised or returned an invalid value; first: "
                      f"theta={errs[0][0]} {errs[0][1]}", RuntimeWarning, stacklevel=3)


def quality(loss, crit_hat, th_true):
    """Diagnostic: compare finite nonnegative criteria; invalid fits cannot certify recovery."""
    err = None
    try:
        ct = float(loss(np.asarray(th_true, float)))
        if not math.isfinite(ct) or ct < 0:
            raise ValueError(f"invalid reference objective value {ct}")
    except Exception as ex:  # noqa: BLE001 -- recorded in the result (crit_true_error)
        ct, err = math.inf, f"{type(ex).__name__}: {ex}"
    valid = err is None and math.isfinite(crit_hat) and crit_hat >= 0
    out = dict(crit_hat=float(crit_hat), crit_true=ct,
               search_ok=bool(valid and crit_hat <= ct * (1 + 1e-6) + 1e-15))
    if err is not None:
        out["crit_true_error"] = err
    return out
