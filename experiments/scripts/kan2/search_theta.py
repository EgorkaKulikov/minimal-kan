"""A-21 shape-parameter search (validation F1/F2 of ES2/ES4).

Coarse tensor grid in log-theta (the nodes of es24_common.GRID) -> local minimization of
the same criterion from NSTART starts until convergence -> best value overall.
Starts: the NSTART best DISCRETE LOCAL MINIMA of the grid (node not above its finite axis
neighbours), filled up by the best remaining nodes. Reason (smoke A-21, f2 eps=1e-2 uniform,
probe/A21-negf2-diag.txt): the 5 best plain nodes all lie on the plateau lam>=2000 of J,
the well node 99.76 is 6th, so "5 best nodes" misses lam*.
2-D: Nelder-Mead in log-theta, initial simplex = half a grid step per axis,
xatol 1e-10, fatol 1e-14*(1+f0), maxiter 400.
1-D: minimize_scalar(bounded) on the segment between the neighbouring grid nodes,
xatol 1e-10, maxiter 400.
Box: local steps are confined to the grid box [min, max] per axis (smoke A-21: unconstrained
Nelder-Mead in ES4-ET left the box to omega=25.13=8pi, omega*h=2pi, degenerate basis with a
spurious J~5e-26).
quality(): diagnostic only (does not enter the choice): criterion at th_hat vs at th*.
"""
import itertools, math
import numpy as np
from scipy.optimize import minimize, minimize_scalar

NSTART, XATOL, FATOL, MAXIT = 5, 1e-10, 1e-14, 400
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


def search(loss, fam, grid, feasible):
    axes, nev = [np.log(np.asarray(v, float)) for v in grid], [0]
    lo, hi = np.array([a[0] for a in axes]), np.array([a[-1] for a in axes])

    def F(z):
        z = np.atleast_1d(np.asarray(z, float))
        th = np.exp(z)
        if np.any(z < lo - 1e-12) or np.any(z > hi + 1e-12) or not feasible(fam, th):
            return math.inf
        nev[0] += 1
        try:
            v = float(loss(th))
        except Exception:
            v = math.inf
        return v if np.isfinite(v) else math.inf

    V = np.full([len(a) for a in axes], math.inf)
    for idx in itertools.product(*map(range, V.shape)):
        V[idx] = F([a[i] for a, i in zip(axes, idx)])
    if not np.isfinite(V).any():
        raise RuntimeError("no finite candidate")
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
    return np.exp(best[1]), best[0], nev[0]


def quality(loss, crit_hat, th_true):
    """Diagnostic: search_ok = crit(th_hat) <= crit(th*)*(1+1e-6)+1e-15."""
    try:
        ct = float(loss(np.asarray(th_true, float)))
    except Exception:
        ct = math.inf
    return dict(crit_hat=float(crit_hat), crit_true=ct,
                search_ok=bool(crit_hat <= ct * (1 + 1e-6) + 1e-15))
