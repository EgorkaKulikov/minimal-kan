"""Bases, grids, collocation sets and one collocation solve (former kan2/scripts/es_common.py)."""
from __future__ import annotations

import numpy as np
import torch

from minimal_kan.basis import ExpPair, ExpTrig, Hyp, MinimalSplineBasis, Poly, TExp, Trig
from minimal_kan.basis import grid as grids
from minimal_kan.baselines import BSplineBasis, ChebyshevBasis
from minimal_kan.fit import lsq

DT = torch.float64
ADMISSIBLE = {"quarter": None, "node04": None, "mid": {"B", "CB3", "CHEB"}}  # DE-4


def np_(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


class Shifted:
    """b_k(t - c): H(p,p) in the coordinate t - c."""
    def __init__(self, base, c):
        self.base, self.c = base, float(c)

    @property
    def n_basis(self):
        return self.base.n_basis

    def eval(self, t, deriv=0):
        return self.base.eval(torch.as_tensor(t, dtype=DT) - self.c, deriv)


def grid(name, N, eps=None, a=0.0, b=1.0):
    if name == "uniform":
        return grids.uniform(N, a, b)
    if name == "shishkin_right":
        return grids.shishkin_right(N, eps, a=a, b=b)
    if name == "shishkin_both":
        return grids.shishkin_both(N, eps, a=a, b=b)
    if name == "geometric":
        return grids.geometric(N, 0.9, "right", a, b)
    raise ValueError(name)


def basis(gen, x, prm):
    a, b, N = float(x[0]), float(x[-1]), x.numel() - 1
    xr = a + b - torch.flip(x, [0])
    lam = prm.get("lam")
    if gen == "B":
        return MinimalSplineBasis(x, Poly())
    if gen == "TE":
        return lsq.Reflected(MinimalSplineBasis(xr, TExp(lam)), a, b)
    if gen == "EP":
        return lsq.Reflected(MinimalSplineBasis(xr, ExpPair(lam, 2 * lam)), a, b)
    if gen == "H":
        c = 0.5 * (a + b)
        return Shifted(MinimalSplineBasis(x - c, Hyp(lam, lam)), c)
    if gen == "ET":
        return MinimalSplineBasis(x, ExpTrig(prm["alpha"], prm["beta"]))
    if gen == "CB3":   # N+2 coefficients, uniform cubic B-splines (cardinal form)
        return BSplineBasis(N - 1, 3, a, b, method="cardinal", cast_input=True, dtype=DT)
    if gen == "CHEB":  # N+2 coefficients, global
        return ChebyshevBasis(N + 1, a, b, input_map="affine", cast_input=True, dtype=DT)
    if gen.startswith("T"):
        return MinimalSplineBasis(x, Trig(float(gen[1:])))
    raise ValueError(gen)


def colloc(x, scheme):
    x = np_(x)
    lo, h = x[:-1], np.diff(x)
    if scheme == "quarter":
        return np.sort(np.concatenate([lo + .25 * h, lo + .75 * h]))
    if scheme == "mid":
        return lo + .5 * h
    if scheme == "node04":       # theta=0.4 in layer coordinate s=1-t
        return np.sort(np.concatenate([x, lo + .6 * h]))
    raise ValueError(scheme)


def test_grid(a, b, layers=()):
    parts = [np.linspace(a, b, 4001)] + [np.linspace(lo, r, 1001) for lo, r in layers]
    return np.unique(np.concatenate(parts))
