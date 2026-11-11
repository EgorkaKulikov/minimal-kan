"""ES1-ES4 helpers used by EC1 (former experiments/kan2/scripts/es_common.py, es24_common.py: only the parts
run_ec1.py touches -- B and H bases, test grid, ES2 targets, A-21 theta search). The search and its grid are
``minimal_kan_bench.common.shape_search``; closed-form ODE solutions are ``common.ode_exact``."""
from __future__ import annotations

import numpy as np
import torch

from minimal_kan.basis import ExpPair, ExpTrig, Hyp, MinimalSplineBasis, Poly, TExp

from ....common import shape_search as ST
from ....common.shape_search import GRID  # noqa: F401  (A-21 grid)

DT, CF = torch.float64, np.array([0.3, 1.0, 0.5])
FAM = {"ET": ExpTrig, "EP": ExpPair, "TE": TExp}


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


def basis_b(x):
    """Quadratic B-splines on the grid x (V_phi = polynomials)."""
    return MinimalSplineBasis(x, Poly())


def basis_h(x, lam):
    """H(lam, lam) in the coordinate centred on the interval (former es_common.basis('H'))."""
    c = 0.5 * (float(x[0]) + float(x[-1]))
    return Shifted(MinimalSplineBasis(x - c, Hyp(lam, lam)), c)


def test_grid(a, b, layers=()):
    parts = [np.linspace(a, b, 4001)] + [np.linspace(lo, r, 1001) for lo, r in layers]
    return np.unique(np.concatenate(parts))


def feasible(fam, th):
    return all(v > 0 for v in th) and not (fam == "EP" and th[1] < 1.15 * th[0])


def search(loss, fam):
    """A-21: log-grid GRID[fam] + local minimization."""
    return ST.search(loss, fam, GRID[fam], feasible)


def phimat(fam, th, t, d=0):
    g = FAM[fam](*map(float, th))
    return np_(g.phi(torch.as_tensor(np.asarray(t, float), dtype=DT), d))


def target(fam, th, a, b):
    """f = alpha . phi(t; th), alpha = CF/||CF.phi||_inf (200001 points): ||f||_inf = 1."""
    al = CF / np.abs(phimat(fam, th, np.linspace(a, b, 200001)) @ CF).max()
    return dict(fam=fam, th=np.array(th, float), al=al, a=a, b=b,
                f=lambda t: phimat(fam, th, t) @ al, df=lambda t: phimat(fam, th, t, 1) @ al)
