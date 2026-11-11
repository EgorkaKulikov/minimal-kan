"""EC3 common part (former experiments/kan2/scripts/ec3_common.py + ec3_io.py): targets on the ES5 P1 k=2
components f = sin 2x in V_T(2), g = e^{-4t} in V_TE(4) on [0, pi] x [0, 1], sup|u| = 1; admissible exact
structures {A, Q, P}; distance D of the trained first-layer edges, S*, D_floor(B); D_2 of the second layer;
training data (ES5: seed 12345, 2000 points) and the 101 x 101 test grid; calibration (i)."""
from __future__ import annotations

import math

import numpy as np
import torch

from minimal_kan.basis import MinimalSplineBasis, Poly, grid
from minimal_kan.fit import lsq

from ...common.pde_problems import DT, N_TEST, N_TR, SEED_DATA

DOM, GAM, LAM = ((0.0, math.pi), (0.0, 1.0)), 2.0, 4.0
NPT, DEAD, N_INT, OK_E = 2001, 1e-8, 8, 1e-3        # n=8 intervals per edge; dead edge: RMS < 1e-8


def F(x):
    return torch.sin(GAM * x)


def G(t):
    return torch.exp(-LAM * t)


def EXP(h):
    return lambda v: torch.exp(-h(v))


def SIN(h):
    return lambda v: torch.sin(h(v))


def COS(h):
    return lambda v: torch.cos(h(v))


def raw_u(tg, X):
    a, b = F(X[..., 0]), G(X[..., 1])
    return {"add": a + b, "sep": a * b, "sepE": torch.exp(-(a + b)), "comp": torch.sin(a + b)}[tg]


def u_scale(tg):
    s = [torch.linspace(lo, hi, 401, dtype=DT) for lo, hi in DOM]
    return float(raw_u(tg, torch.stack(torch.meshgrid(*s, indexing="ij"), -1)).abs().max())


def structures(tg, w):
    """[(name, {input: [components]}, outer)]; w = first-layer width (1 for [2,1])."""
    A = ("A", {0: [F], 1: [G]}, "A")
    if w == 1 or tg == "add":
        return [A]
    if tg == "sep":
        return [("Q", {0: [F], 1: [G]}, "sq")]
    if tg == "sepE":
        return [A, ("Q", {0: [EXP(F)], 1: [EXP(G)]}, "sq")]
    return [A] + ([("P", {0: [SIN(F), COS(F)]}, "sq")] if w == 4 else [])   # P: x only


def pts(p):
    return torch.linspace(*DOM[p], NPT, dtype=DT)


def dist(phi, cols):
    """||phi - proj_{span{1, cols}} phi|| / ||phi - mean||; None for a dead edge."""
    phi = np.asarray(phi, float)
    den = np.linalg.norm(phi - phi.mean())
    if not np.isfinite(den) or den < DEAD * math.sqrt(len(phi)):
        return None
    A = np.column_stack([np.ones_like(phi)] + [np.asarray(c, float) for c in cols])
    if not np.all(np.isfinite(A)):
        return None
    c, *_ = np.linalg.lstsq(A, phi, rcond=None)
    return float(np.linalg.norm(phi - A @ c) / den)


@torch.no_grad()
def edge(L, q, p, t):
    if hasattr(L, "edge_function"):
        return L.edge_function(q, p, t).numpy()
    return (L.bases[p].eval(t, 0) @ L.coef[q, p, :]).numpy()      # EdgeKANLayer (competitors)


def d_struct(L1, w, S):
    """max over inputs of S of min over live edges of the input; (D, dead_input)."""
    worst = 0.0
    for p, comps in S[1].items():
        t = pts(p)
        cols = [c(t).numpy() for c in comps]
        ds = [d for d in (dist(edge(L1, q, p, t), cols) for q in range(w)) if d is not None]
        if not ds:
            return 1.0, True
        worst = max(worst, min(ds))
    return worst, False


def D_metric(L1, w, tg):
    by = {S[0]: d_struct(L1, w, S) for S in structures(tg, w)}
    s = min(by, key=lambda k: by[k][0])
    return dict(D=by[s][0], S_star=s, D_by_S={k: v[0] for k, v in by.items()},
                dead_input=by[s][1], t_unchecked=s == "P")


def D_floor(tg, w):
    """min_S max_components ||c - P_B c|| / ||c - mean||; P_B: LSQ on the B edge space (n=8)."""
    by = {}
    for name, comp, _ in structures(tg, w):
        v = 0.0
        for p, cs in comp.items():
            t = pts(p)
            Ad = lsq.design(MinimalSplineBasis(grid.uniform(N_INT, *DOM[p]), Poly()), t)
            for c in cs:
                y = c(t).numpy()
                co, *_ = np.linalg.lstsq(Ad, y, rcond=None)
                v = max(v, float(np.linalg.norm(y - Ad @ co) / np.linalg.norm(y - y.mean())))
        by[name] = v
    return min(by.values()), by


def data():
    """ES5 training points (seed 12345, N_TR=2000) and the 101x101 test grid on DOM."""
    r = torch.rand(N_TR, 2, generator=torch.Generator().manual_seed(SEED_DATA), dtype=DT)
    lo, hi = (torch.tensor([d[i] for d in DOM], dtype=DT) for i in (0, 1))
    s = [torch.linspace(a, b, N_TEST, dtype=DT) for a, b in DOM]
    return lo + (hi - lo) * r, torch.stack(torch.meshgrid(*s, indexing="ij"), -1).reshape(-1, 2)
