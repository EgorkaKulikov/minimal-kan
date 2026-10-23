#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostic for part S of T-ML-6 (not a protocol step): which of the two double
paths (eq:ds-omega formula, autograd) deviates from an mpmath reference of
d_s omega_j (central difference at dps = 50, eta = 1e-20).  Writes raw/diag-S-mpmath.json."""
import os
import sys

import mpmath as mp
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "common"))
sys.path.insert(0, _HERE)
import gk_harness as H  # noqa: E402
from run_tml6_deriv import S_CASES, _cfg, _points  # noqa: E402
from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis  # noqa: E402
from minimal_kan.core.shape_derivative import dbasis_dshape  # noqa: E402

mp.mp.dps = 50
F64 = torch.float64


def phi(fam, kw, t, der):
    if fam == "T":
        g = kw["gamma"]
        return mp.matrix([der == 0, g ** der * mp.sin(g * t + der * mp.pi / 2), g ** der * mp.cos(g * t + der * mp.pi / 2)])
    if fam == "H":
        k = kw["p"]
        if der == 0:
            return mp.matrix([1, mp.sinh(k * t), mp.cosh(k * t)])
        return mp.matrix([0, k * mp.cosh(k * t), k * mp.sinh(k * t)])
    if fam == "EP":
        l1, l2 = kw["l1"], kw["l2"]
        return mp.matrix([der == 0, l1 ** der * mp.e ** (l1 * t), l2 ** der * mp.e ** (l2 * t)])
    mu, g = kw["mu"], kw["gamma"]
    e, c, s = mp.e ** (-mu * t), mp.cos(g * t), mp.sin(g * t)
    if der == 0:
        return mp.matrix([1, e * c, e * s])
    return mp.matrix([0, e * (-mu * c - g * s), e * (-mu * s + g * c)])


def cr(u, v):
    return mp.matrix([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


def omega(fam, kw, n, tt, d):
    a, h = mp.mpf(-1), mp.mpf(2) / n
    X = [a + j * h for j in range(-2, n + 3)]
    k = min(max(int(mp.floor((tt - a) / h)), 0), n - 1)
    A = mp.matrix(3, 3)
    for c, m in enumerate((k - 2, k - 1, k)):
        P1, Q1 = phi(fam, kw, X[m + 3], 0), phi(fam, kw, X[m + 3], 1)
        D = cr(phi(fam, kw, X[m + 4], 0), phi(fam, kw, X[m + 4], 1))
        al = sum(D[i] * P1[i] for i in range(3)) / sum(D[i] * Q1[i] for i in range(3))
        for r in range(3):
            A[r, c] = P1[r] - al * Q1[r]
    return k, mp.lu_solve(A, phi(fam, kw, tt, d))


def ref_ds(fam, kw, lib, n, tt, d, eta=mp.mpf("1e-20")):
    up, dn = {k: mp.mpf(v) for k, v in kw.items()}, {k: mp.mpf(v) for k, v in kw.items()}
    if lib == "kappa":
        up["p"] += eta; dn["p"] -= eta
    else:
        up[lib] += eta; dn[lib] -= eta
    k, wu = omega(fam, up, n, tt, d)
    _, wd = omega(fam, dn, n, tt, d)
    return k, [(wu[i] - wd[i]) / (2 * eta) for i in range(3)]


def main():
    out = []
    for fam, kw, lib, sign, pname in S_CASES:
        n = 20
        t = _points(n)[::7]
        for d in (0, 1):
            B = MinimalSplineBasis(_cfg(fam, n, kw))
            D = dbasis_dshape(B, t, lib, d).detach()
            Bt = MinimalSplineBasis(_cfg(fam, n, kw, trainable=True))
            prm = [Bt.gen.p, Bt.gen.q] if lib == "kappa" else [getattr(Bt.gen, lib)]
            vals, idx = Bt.basis_sparse(t, d)
            J = torch.zeros(t.numel(), n + 2, dtype=F64)
            for c in range(3):
                for i in range(t.numel()):
                    J[i, idx[i, c]] += sum(torch.autograd.grad(vals[i, c], prm, retain_graph=True))
            R = torch.zeros_like(D)
            for i, tt in enumerate(t.tolist()):
                k, w = ref_ds(fam, kw, lib, n, mp.mpf(tt), d)
                for c in range(3):
                    R[i, k + c] = float(w[c])
            sc = float(R.abs().max())
            out.append({"family": fam, "param": pname, "n": n, "deriv": d,
                        "formula_vs_mp": float((D - R).abs().max()) / sc,
                        "autograd_vs_mp": float((J - R).abs().max()) / sc,
                        "formula_vs_autograd": float((D - J).abs().max()) / sc})
            print(out[-1], flush=True)
    H.write_json(os.path.join(_HERE, "raw", "diag-S-mpmath.json"), {"provenance": H.provenance(), "rows": out})


if __name__ == "__main__":
    main()
