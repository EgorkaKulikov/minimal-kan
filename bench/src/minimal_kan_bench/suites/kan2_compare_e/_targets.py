"""One-dimensional targets and grids of the kan2 network comparisons (former experiments/kan2/scripts
ec1_common.target / grids_for, es24_common.target): f2 (ES1 boundary layer, reflected TE(1/eps)),
ET(a, b) on [0, 4], EP(p, q) on [0, 1] -- f = alpha . phi(t; theta) with ||f||_inf = 1.

Shared by the network-comparison experiments of suite kan2_compare_e (EC2 training; later EC1, EX1/EX2).
Only the target kinds used there are ported ('f2', 'ET', 'EP'); ES3 kinds stay in suite ode_e.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from minimal_kan.basis import ExpPair, ExpTrig, TExp

from ...common.ode import test_grid
from ...common.ode_exact import es1_exact

DT = torch.float64
FAM = {"ET": ExpTrig, "EP": ExpPair, "TE": TExp}
CF = np.array([0.3, 1.0, 0.5])          # ES2 combination of the three generating components


def phimat(fam, th, t, d=0):
    g = FAM[fam](*map(float, th))
    return g.phi(torch.as_tensor(np.asarray(t, float), dtype=DT), d).detach().cpu().numpy()


def _es2(fam, th, a, b):
    al = CF / np.abs(phimat(fam, th, np.linspace(a, b, 200001)) @ CF).max()
    return al, (lambda t: phimat(fam, th, t) @ al)


def target(s):
    """'f2:EPS' (ES1, reflected TE(1/eps)) | 'ET:a,b' on [0, 4] | 'EP:p,q' on [0, 1]."""
    kind, _, arg = s.partition(":")
    v = [float(x) for x in arg.split(",")] if arg else []
    if kind == "f2":
        eps = v[0]
        u, du, f = es1_exact("f2", eps)
        return dict(f=u, d1=du, d2=lambda t: (du(t) - f(t)) / eps, a=0.0, b=1.0, fam="TE",
                    th=np.array([1 / eps]), layers=[(max(0.0, 1 - 3 * eps * math.log(1 / eps)), 1.0)])
    if kind not in ("ET", "EP"):
        raise ValueError(f"target kind {kind!r} is not ported to kan2_compare_e")
    a, b = (0.0, 4.0) if kind == "ET" else (0.0, 1.0)
    al, f = _es2(kind, v, a, b)
    return dict(f=f, d1=lambda t: phimat(kind, v, t, 1) @ al, d2=lambda t: phimat(kind, v, t, 2) @ al,
                a=a, b=b, fam=kind, th=np.array(v), layers=[], al=al)


def grids_for(T, M=1024, ML=512):
    """Fit: cell midpoints (M on [a, b], ML per layer). Test: ES1 grid (4001 + 1001 per layer)."""
    a, b = T["a"], T["b"]
    tf = np.unique(np.concatenate([a + (np.arange(M) + .5) * (b - a) / M] +
                                  [lo + (np.arange(ML) + .5) * (r - lo) / ML for lo, r in T["layers"]]))
    tt = np.sort(np.asarray(test_grid(a, b, T["layers"]), float))
    i = np.clip(np.searchsorted(tt, tf), 1, len(tt) - 1)
    d = np.minimum(abs(tf - tt[i - 1]), abs(tf - tt[i])).min()
    assert d > 1e-12, "fit grid coincides with test grid (min dist %g)" % d
    return tf, tt


def generating(T, th):
    """Generating object of the special edge for target T at shape parameter th."""
    return FAM[T["fam"]](*map(float, th))
