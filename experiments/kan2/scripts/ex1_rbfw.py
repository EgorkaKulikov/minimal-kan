# -*- coding: utf-8 -*-
"""EX1 (plan experiment-plan-EX.md §1, -p2; A-41): Gaussian RBF with width chosen on a validation grid (RBF-w).
m uniform centres, w = c h, h = (b-a)/(m-1); c in CG chosen at every level N (and every dense n) on the validation
grid only (min E_val; within TIE rel. -> smaller c); fit lsq.fit_edge (SVD, rcond 1e-13); record by ec1_util.cell
(E, E_d1, E_d2 on the EC1 test grid, cond, rank_def, ill_cond); N_par = m + 1 (c chosen from data); c_edge: c* = max CG."""
import math, time
import numpy as np
import ec1_util as U
from minimal_kan.kan2 import lsq
from minimal_kan.kan2.competitors import GaussianRBFBasis as RBF
VOFF = 100     # A-45 (M3): validation noise seed = VOFF + data seed
CG, TIE, INF = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0), 1e-3, math.inf


def val_grid(T):
    a, b = T["a"], T["b"]
    return np.unique(np.concatenate([a + (np.arange(1000) + 1 / 3) * (b - a) / 1000] +
                                    [l + (np.arange(500) + 1 / 3) * (r - l) / 500 for l, r in T["layers"]]))


def check_grids(tv, tf, tt):
    for g in (tf, tt):
        s = np.sort(g)
        i = np.clip(np.searchsorted(s, tv), 1, len(s) - 1)
        d = np.minimum(abs(tv - s[i - 1]), abs(tv - s[i])).min()
        assert d > 1e-12, "validation grid coincides with fit/test grid (%g)" % d


def basis(T, m, c):
    return RBF(m, T["a"], T["b"], width=c * (T["b"] - T["a"]) / (m - 1))


def noisy_fv(T, tf, tv, seed):
    """A-45 (M3), theta-hat_n cells: fit values = ec1_dense.noisy(f(tf), seed) (the theta-hat_n search data of this data
    seed), validation values = ec1_dense.noisy(f(tv), VOFF + seed); coefficients and E still on exact data (as EC1)."""
    import ec1_dense as D
    return D.noisy(T["f"](tf), seed), D.noisy(T["f"](tv), VOFF + seed)


def select_c(T, m, tf, tv, yf=None, yv=None):
    """c* by the validation error only (the test grid is not an argument); noisy yf, yv for theta-hat_n cells."""
    yf, yv, ev = T["f"](tf) if yf is None else yf, T["f"](tv) if yv is None else yv, []
    for c in CG:
        try:
            B = basis(T, m, c)
            co, _ = lsq.fit_edge(B, tf, yf)
            ev.append(float(lsq.rel_l2(lsq.evaluate(B, co, tv), yv)[0]))
        except Exception:                                   # noqa: BLE001
            ev.append(INF)
    e0 = min(ev)
    return CG[min(i for i, e in enumerate(ev) if e <= e0 * (1 + TIE))], ev


def record(T, N, tf, tv, tt, aux=False, seed=None):
    m = N - 1
    if m < 3:
        return None
    t0 = time.time()
    c, ev = select_c(T, m, tf, tv, *(noisy_fv(T, tf, tv, seed) if seed else (None, None)))
    try:
        r = U.cell(basis(T, m, c), T, tf, tt)
    except Exception as e:                                  # noqa: BLE001  recorded, not dropped
        r = dict(E=INF, E_d1=INF, E_d2=INF, error=repr(e)[:200])
    return dict(r, N=N, n=m, L=N, aux=aux, c=c, c_edge=c == CG[-1], E_val=ev, seed=seed, t=time.time() - t0)
