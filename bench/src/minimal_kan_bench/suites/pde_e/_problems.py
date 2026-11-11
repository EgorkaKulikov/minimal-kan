"""Model PDEs P1-P4 of ES5 (former experiments/kan2/scripts/es5_problems.py): exact solutions, R-term
splits u = sum_r f_r(x) g_r(y) normalised sup|f_r| = sup|g_r|, training points and test grid.

    P1 heat           u = exp(-k^2 t) sin(k x),            (x, t) in [0, pi] x [0, 1],   Trig(k) x TExp(k^2)
    P2 Helmholtz      u = sin(m pi x) sin(m pi y),         [0, 1]^2,                    Trig(m pi) x Trig(m pi)
    P3 boundary layer u = g_eps(x) sin(pi y),              [0, 1]^2, x reflected,        TExp(1/eps) x Trig(pi)
    P4 Stokes layer   u = exp(-k x) cos(om t - k x), k = sqrt(om/2), R = 2,              ExpTrig(k, k) x Trig(om)
"""
from __future__ import annotations

import math

import torch

from minimal_kan.basis import ExpTrig, TExp, Trig

DT = torch.float64
CONFIGS = [("P1", 1), ("P1", 2), ("P1", 3), ("P2", 1), ("P2", 2), ("P2", 4),
           ("P3", 0.1), ("P3", 0.05), ("P3", 0.02), ("P4", 2), ("P4", 8), ("P4", 32)]
N_TR, SEED_DATA, N_TEST, N_SUP = 2000, 12345, 101, 20001
S, C, E = torch.sin, torch.cos, torch.exp


def _gex(x, e):
    return (E(-(1 - x) / e) - math.exp(-1 / e)) / (1 - math.exp(-1 / e))


class Problem:
    """gen = (phi_x, phi_y/t); refl[p]: input p enters the edge as a+b-x (reflected TE)."""

    def __init__(self, task, par):
        self.task, self.par, self.refl = task, par, (False, False)
        if task == "P1":
            k = float(par)
            self.dom, self.vars = ((0.0, math.pi), (0.0, 1.0)), ("x", "t")
            self.u = lambda X: E(-k * k * X[..., 1]) * S(k * X[..., 0])
            f, g = [lambda x: S(k * x)], [lambda t: E(-k * k * t)]
            self.gen = (Trig(k), TExp(k * k))
        elif task == "P2":
            w = par * math.pi
            self.dom, self.vars = ((0.0, 1.0), (0.0, 1.0)), ("x", "y")
            self.u = lambda X: S(w * X[..., 0]) * S(w * X[..., 1])
            f, g = [lambda x: S(w * x)], [lambda y: S(w * y)]
            self.gen = (Trig(w), Trig(w))
        elif task == "P3":
            e = float(par)
            self.dom, self.vars, self.refl = ((0.0, 1.0), (0.0, 1.0)), ("x", "y"), (True, False)
            self.u = lambda X: _gex(X[..., 0], e) * S(math.pi * X[..., 1])
            f, g = [lambda x: _gex(x, e)], [lambda y: S(math.pi * y)]
            self.gen = (TExp(1.0 / e), Trig(math.pi))
        elif task == "P4":
            om = float(par)
            k = math.sqrt(om / 2)
            self.dom, self.vars = ((0.0, 2 * math.pi / k), (0.0, 2 * math.pi / om)), ("x", "t")
            self.u = lambda X: E(-k * X[..., 0]) * C(om * X[..., 1] - k * X[..., 0])
            f = [lambda x: E(-k * x) * C(k * x), lambda x: E(-k * x) * S(k * x)]
            g = [lambda t: C(om * t), lambda t: S(om * t)]
            self.gen = (ExpTrig(k, k), Trig(om))
        else:
            raise ValueError(task)
        self.R = len(f)
        self._normalise(f, g)

    def _normalise(self, f, g):
        sx, sy = (torch.linspace(lo, hi, N_SUP, dtype=DT) for lo, hi in self.dom)
        self.f, self.g, self.alpha, self.sup_raw = [], [], [], []
        for fr, gr in zip(f, g):
            mf, mg = float(fr(sx).abs().max()), float(gr(sy).abs().max())
            a = math.sqrt(mg / mf)
            self.alpha.append(a)
            self.sup_raw.append([mf, mg])          # list, as stored in JSON
            self.f.append(lambda x, fr=fr, a=a: a * fr(x))
            self.g.append(lambda y, gr=gr, a=a: gr(y) / a)

    def usplit(self, X):
        return sum(fr(X[..., 0]) * gr(X[..., 1]) for fr, gr in zip(self.f, self.g))

    def beta_h(self, n_int):
        """max beta*h over T / ET edges (S1-a requires < pi)."""
        out = 0.0
        for gn, (lo, hi) in zip(self.gen, self.dom):
            b = getattr(gn, "gamma", None)
            b = getattr(gn, "beta", None) if b is None else b
            if b is not None:
                out = max(out, float(b) * (hi - lo) / n_int)
        return out

    def test_grid(self):
        a = [torch.linspace(lo, hi, N_TEST, dtype=DT) for lo, hi in self.dom]
        X, Y = torch.meshgrid(a[0], a[1], indexing="ij")
        return torch.stack([X.reshape(-1), Y.reshape(-1)], -1)

    def train_points(self):
        gen = torch.Generator().manual_seed(SEED_DATA)
        r = torch.rand(N_TR, 2, generator=gen, dtype=DT)
        lo = torch.tensor([d[0] for d in self.dom], dtype=DT)
        hi = torch.tensor([d[1] for d in self.dom], dtype=DT)
        return lo + (hi - lo) * r
