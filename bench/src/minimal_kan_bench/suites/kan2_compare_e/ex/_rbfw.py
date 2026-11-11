"""EX1 Gaussian RBF with a width chosen on a validation grid, RBF-w (former experiments/kan2/scripts/ex1_rbfw.py).

m uniform centres, w = c h, h = (b - a)/(m - 1); c in CG chosen at every level N (and every dense n) on the
validation grid only (min E_val; within TIE rel. -> smaller c); fit lsq.fit_edge (SVD, rcond 1e-13); record by the
EC1 cell (E, E_d1, E_d2 on the EC1 test grid, cond, rank_def, ill_cond); N_par = m + 1; c_edge: c* = max CG.
theta-hat_n cells (A-45 M3): fit values noisy(f(tf), q), validation values noisy(f(tv), VOFF + q); coefficients and
E on exact data. Numerics verbatim.
"""
from __future__ import annotations

import math
import time

import numpy as np

from minimal_kan.baselines import kan2_rbf
from minimal_kan.fit import lsq

from ..ec1 import _cell as G
from ..ec1._pair import noisy

VOFF = 100     # A-45 (M3): validation noise seed = VOFF + data seed
CG, TIE, INF = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0), 1e-3, math.inf


def val_grid(T):
    a, b = T["a"], T["b"]
    return np.unique(np.concatenate([a + (np.arange(1000) + 1 / 3) * (b - a) / 1000] +
                                    [lo + (np.arange(500) + 1 / 3) * (r - lo) / 500 for lo, r in T["layers"]]))


def check_grids(tv, tf, tt):
    for g in (tf, tt):
        s = np.sort(g)
        i = np.clip(np.searchsorted(s, tv), 1, len(s) - 1)
        d = np.minimum(abs(tv - s[i - 1]), abs(tv - s[i])).min()
        assert d > 1e-12, "validation grid coincides with fit/test grid (%g)" % d


def basis(T, m, c):
    return kan2_rbf(m, T["a"], T["b"], width=c * (T["b"] - T["a"]) / (m - 1))


def noisy_fv(T, tf, tv, seed):
    return noisy(T["f"](tf), seed), noisy(T["f"](tv), VOFF + seed)


def select_c(T, m, tf, tv, yf=None, yv=None, grid=CG):
    """c* by the validation error only (the test grid is not an argument); noisy yf, yv for theta-hat_n cells."""
    yf, yv, ev = T["f"](tf) if yf is None else yf, T["f"](tv) if yv is None else yv, []
    for c in grid:
        try:
            B = basis(T, m, c)
            co, _ = lsq.fit_edge(B, tf, yf)
            ev.append(float(lsq.rel_l2(lsq.evaluate(B, co, tv), yv)[0]))
        except Exception:                                   # noqa: BLE001
            ev.append(INF)
    e0 = min(ev)
    return grid[min(i for i, e in enumerate(ev) if e <= e0 * (1 + TIE))], ev


def record(T, N, tf, tv, tt, aux=False, seed=None, grid=CG):
    m = N - 1
    if m < 3:
        return None
    t0 = time.time()
    c, ev = select_c(T, m, tf, tv, *(noisy_fv(T, tf, tv, seed) if seed else (None, None)), grid=grid)
    try:
        r = G.cell(basis(T, m, c), T, tf, tt)
    except Exception as e:                                  # noqa: BLE001  recorded, not dropped
        r = dict(E=INF, E_d1=INF, E_d2=INF, error=repr(e)[:200])
    return dict(r, N=N, n=m, L=N, aux=aux, c=c, c_edge=c == grid[-1], E_val=ev, seed=seed, t=time.time() - t0)
