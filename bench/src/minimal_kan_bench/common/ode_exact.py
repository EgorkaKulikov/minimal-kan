"""Closed-form solutions of ES1 (f1, f2) and ES3 (a)-(d) (former experiments/kan2/scripts/es_exact.py)."""
from __future__ import annotations

import math

import numpy as np

ZETA, W0 = 0.5, 5.0
WD = math.sqrt(W0 ** 2 - ZETA ** 2)
S3 = math.sin(3.0)
COMP = ["B", "CB3", "CHEB"]


def problem(pid, eps=None):
    if pid == "a":   # -eps^2 u'' + u = 1, two layers; u in V_H(1/eps,1/eps)
        e1 = math.exp(-1 / eps)
        g = lambda t: np.exp(-t / eps) + np.exp(-(1 - t) / eps)  # noqa: E731
        tl = min(0.5, 3 * eps * math.log(1 / eps))
        return dict(a=0., b=1., co=lambda t: (1.0, 0.0, -eps * eps), f=lambda t: 1.0 + 0 * t,
                    bc=[(0., 0, 0.), (1., 0, 0.)],
                    u=lambda t: np.expm1(-t / eps) * np.expm1(-(1 - t) / eps) / (1 + e1),
                    du=lambda t: (np.exp(-t / eps) - np.exp(-(1 - t) / eps)) / (eps * (1 + e1)),
                    d2u=lambda t: -g(t) / (eps * eps * (1 + e1)), gens=["H"] + COMP,
                    grids=["uniform", "shishkin_both"], prm={"lam": 1 / eps},
                    layers=[(0., tl), (1 - tl, 1.)])
    if pid == "b":   # u''+2 zeta u'+w0^2 u=0, u(0)=1, u'(0)=0; u in V_ET(zeta,wd)
        u = lambda t: np.exp(-ZETA * t) * (np.cos(WD * t) + ZETA / WD * np.sin(WD * t))  # noqa: E731
        du = lambda t: -W0 ** 2 / WD * np.exp(-ZETA * t) * np.sin(WD * t)  # noqa: E731
        return dict(a=0., b=4., co=lambda t: (W0 ** 2, 2 * ZETA, 1.0), f=lambda t: 0 * t,
                    bc=[(0., 0, 1.), (0., 1, 0.)], u=u, du=du,
                    d2u=lambda t: -2 * ZETA * du(t) - W0 ** 2 * u(t), gens=["ET"] + COMP,
                    grids=["uniform"], prm={"alpha": ZETA, "beta": WD}, layers=[])
    if pid == "c":   # u''+(1+t^2)u=f, u=sin 3t
        return dict(a=0., b=1., co=lambda t: (1 + t * t, 0.0, 1.0),
                    f=lambda t: (t * t - 8) * np.sin(3 * t), bc=[(0., 0, 0.), (1., 0, S3)],
                    u=lambda t: np.sin(3 * t), du=lambda t: 3 * np.cos(3 * t),
                    d2u=lambda t: -9 * np.sin(3 * t), gens=["T3", "T1"] + COMP,
                    grids=["uniform"], prm={}, layers=[])
    if pid == "d":   # u''+u=f, u=sin 3t+0.1 t^3
        return dict(a=0., b=1., co=lambda t: (1.0, 0.0, 1.0),
                    f=lambda t: -8 * np.sin(3 * t) + 0.6 * t + 0.1 * t ** 3,
                    bc=[(0., 0, 0.), (1., 0, S3 + 0.1)],
                    u=lambda t: np.sin(3 * t) + 0.1 * t ** 3,
                    du=lambda t: 3 * np.cos(3 * t) + 0.3 * t * t,
                    d2u=lambda t: -9 * np.sin(3 * t) + 0.6 * t, gens=["T1", "T3"] + COMP,
                    grids=["uniform"], prm={}, layers=[])
    raise ValueError(pid)


def es1_exact(fid, eps):
    """-eps u''+u'=1+k cos(pi t), u(0)=u(1)=0; k=0 (f1, u in V_TE) or 1 (f2)."""
    k, pi = (1.0 if fid == "f2" else 0.0), math.pi
    d = 1 + (eps * pi) ** 2
    A, B = k * eps / d, k / (pi * d)
    C2 = (2 * A - 1) / -math.expm1(-1 / eps)
    E = lambda t: np.exp(-(1 - t) / eps)  # noqa: E731

    def u(t):
        # Subtract the exact boundary value at the nearest endpoint using
        # expm1 and cos(z)-1=-2*sin(z/2)**2, avoiding cancellation.
        t = np.asarray(t)
        s = 1 - t
        left = t - 2 * A * np.sin(pi * t / 2)**2 + B * np.sin(pi * t)
        left += C2 * E(t) * -np.expm1(-t / eps)
        right = -s + 2 * A * np.sin(pi * s / 2)**2 + B * np.sin(pi * s) + C2 * np.expm1(-s / eps)
        return np.where(t <= .5, left, right)

    du = lambda t: 1 - A * pi * np.sin(pi * t) + B * pi * np.cos(pi * t) + C2 * E(t) / eps  # noqa: E731
    f = lambda t: 1 + k * np.cos(pi * t)  # noqa: E731
    return u, du, f
