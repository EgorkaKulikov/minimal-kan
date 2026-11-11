"""EQ1 numerics on minimal_kan.basis / minimal_kan.fit (port of experiments/kan2/scripts/eq_common.py, run_eq1.run).

f = B c (coef) or f = B Lam v (nodal, Lam of a QI operator); gradient H v - g, H = Lam^T G Lam (one edge).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from minimal_kan.basis import MinimalSplineBasis, Poly, Trig, grid
from minimal_kan.fit.qi import make_qi

DT, A0, B0, NT = torch.float64, -1.0, 1.0, 2000
VARS = ("coef", "theta", "interp", "schoenberg", "nodes")
GENS = {"B": lambda: Poly(), "T2": lambda: Trig(2.0)}
F = {"f1": (lambda t: np.sin(2 * t), lambda t: 2 * np.cos(2 * t)),
     "f2": (lambda t: np.exp(t) * np.sin(5 * t), lambda t: np.exp(t) * (np.sin(5 * t) + 5 * np.cos(5 * t))),
     "f3": (lambda t: np.tanh(20 * (t - .3)), lambda t: 20 / np.cosh(20 * (t - .3)) ** 2)}
SUP = {k: np.abs(f(np.linspace(A0, B0, 200001))).max() for k, (f, _) in F.items()}


def T(a):
    return torch.as_tensor(np.asarray(a), dtype=DT)


def setup(gen, n):
    bas = MinimalSplineBasis(grid.uniform(n, A0, B0), GENS[gen]())
    out = {"coef": (torch.eye(bas.n_basis, dtype=DT), None)}
    for k in VARS[1:]:
        q = make_qi(k, bas)
        out[k] = (q.matrix().detach().clone(), bas.eval(q.points()).detach())
    return bas, out


class Cell:
    def __init__(self, bas, fname, n, K, sigma, noise_seed):
        f, df = F[fname]
        s = SUP[fname]
        self.data_seed, self.K, self.Kv = 1000 * n + K, K, max(2, math.ceil(.25 * K))
        rd = np.random.default_rng(self.data_seed)
        t, tv = np.sort(rd.uniform(A0, B0, K)), np.sort(rd.uniform(A0, B0, self.Kv))
        rn = np.random.default_rng(noise_seed)
        self.y = T(f(t) / s + sigma * rn.standard_normal(K))
        self.yv = T(f(tv) / s + sigma * rn.standard_normal(self.Kv))
        self.B, self.Bv = bas.eval(T(t)).detach(), bas.eval(T(tv)).detach()
        tt = np.linspace(A0, B0, NT)
        self.Bt, self.Bd = bas.eval(T(tt)).detach(), bas.eval(T(tt), 1).detach()
        self.ft, self.dft = T(f(tt) / s), T(df(tt) / s)
        self.Gt, self.ff = self.Bt.T @ self.Bt / NT, (self.ft @ self.ft / NT).item()
        self.G, self.b = self.B.T @ self.B / K, self.B.T @ self.y / K
        self.c_lsq = torch.linalg.lstsq(self.B, self.y[:, None], driver="gelsd").solution[:, 0]
        self.E_lsq = self.err(self.c_lsq)

    def err(self, c, d=0):
        Bt, Fv = (self.Bt, self.ft) if d == 0 else (self.Bd, self.dft)
        return ((Bt @ c - Fv).norm() / Fv.norm()).item()

    def dist(self, c, ref=None):
        e = c - (self.c_lsq if ref is None else ref)
        return math.sqrt(max((e @ self.Gt @ e).item(), 0.0) / self.ff)

    def val(self, c):
        return ((self.Bv @ c - self.yv).norm() / self.yv.norm()).item()


def spectrum(H):
    ev = torch.linalg.eigvalsh(H)
    lm = ev.max().item()
    return lm, ev[ev > 1e-12 * lm].min().item()


def train(cell, Lam, H, g, opt, eta, max_steps=20000, v0=None, ref=None):
    """GD (step eta) or Adam (lr 1e-2); k_tol at dist <= 1e-6, stop at dist <= 1e-10 (A-18)."""
    v = torch.zeros(H.shape[0], dtype=DT) if v0 is None else v0.clone()
    v.requires_grad_()
    o = torch.optim.Adam([v], lr=1e-2, betas=(.9, .999), eps=1e-8) if opt == "adam" else None
    k_tol, stop, t0 = None, "max_steps", time.perf_counter()
    with torch.no_grad():
        for k in range(max_steps + 1):
            gr = H @ v - g
            gn = gr.norm().item()
            dk = cell.dist(Lam @ v, ref)
            if k_tol is None and dk <= 1e-6:
                k_tol = k
            if dk <= 1e-10:
                stop = "dist"
                break
            if gn < 1e-14 or not gn < 1e100:
                stop = "grad" if gn < 1e-14 else "diverged"
                break
            if k == max_steps:
                break
            if o:
                v.grad = gr
                o.step()
            else:
                v -= eta * gr
    return v.detach(), dict(steps=k, stop_reason=stop, grad_norm=gn, k_tol=k_tol,
                            time_s=time.perf_counter() - t0)
