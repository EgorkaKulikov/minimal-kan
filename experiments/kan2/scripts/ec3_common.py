"""EC3 common (plan experiment-plan-EC-p3.md, -p5.md v4): targets on ES5 P1 k=2 components
f = sin 2x in V_T(2), g = e^{-4t} in V_TE(4), [0,pi]x[0,1], sup|u| = 1 (A-15); admissible exact
structures (p3 table); D, S*, D_floor(B); calibration f -> a f + b (span{1, components})."""
import math
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from es5_problems import DT                          # noqa: E402  (also puts src/ on sys.path)
from minimal_kan.kan2 import grids, lsq                          # noqa: E402
from minimal_kan.kan2.basis import MinimalSplineBasis as MSB     # noqa: E402
from minimal_kan.kan2.generating import Poly                     # noqa: E402

DOM, GAM, LAM = ((0.0, math.pi), (0.0, 1.0)), 2.0, 4.0
NPT, DEAD, N_INT, OK_E = 2001, 1e-8, 8, 1e-3        # p3: n=8 per edge; dead edge: RMS < 1e-8
F = lambda x: torch.sin(GAM * x)                     # noqa: E731
G = lambda t: torch.exp(-LAM * t)                    # noqa: E731
EXP = lambda h: (lambda v: torch.exp(-h(v)))         # noqa: E731
SIN = lambda h: (lambda v: torch.sin(h(v)))          # noqa: E731
COS = lambda h: (lambda v: torch.cos(h(v)))          # noqa: E731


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
    return [A] + ([("P", {0: [SIN(F), COS(F)]}, "sq")] if w == 4 else [])   # P: x only (p3, p5 (iv))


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
    return (L.bases[p].eval(t, 0) @ L.coeffs[p][q]).numpy()      # BasisKANLayer (competitors)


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
            Ad = lsq.design(MSB(grids.uniform(N_INT, *DOM[p]), Poly()), t)
            for c in cs:
                y = c(t).numpy()
                co, *_ = np.linalg.lstsq(Ad, y, rcond=None)
                v = max(v, float(np.linalg.norm(y - Ad @ co) / np.linalg.norm(y - y.mean())))
        by[name] = v
    return min(by.values()), by
