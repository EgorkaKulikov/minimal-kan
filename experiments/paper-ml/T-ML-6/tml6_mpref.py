# -*- coding: utf-8 -*-
"""mpmath reference for part S of T-ML-6: d_s omega_j at dps = 50.

omega_j on the uniform grid of [-1, 1] with step 2/n and two external nodes on
each side is computed from the chain (alpha-form of the canonical vectors) and a
3 x 3 solve at 50 digits; d_s omega_j is the central difference with eta = 1e-20,
whose truncation error is far below double precision.  Supervisor decision
(round-log ML wave 1, stream S): this is the reference of part S; the double
paths (eq:ds-omega formula, autograd) are compared with it.
"""
import mpmath as mp

mp.mp.dps = 50


def phi(fam, kw, t, der):
    if fam == "T":
        g = kw["gamma"]
        return mp.matrix([der == 0, g ** der * mp.sin(g * t + der * mp.pi / 2),
                          g ** der * mp.cos(g * t + der * mp.pi / 2)])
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


def _cross(u, v):
    return mp.matrix([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


def omega(fam, kw, n, tt, d):
    """(k, [omega_{k-2}, omega_{k-1}, omega_k]^{(d)}(tt)) on the interval k containing tt."""
    a, h = mp.mpf(-1), mp.mpf(2) / n
    X = [a + j * h for j in range(-2, n + 3)]
    k = min(max(int(mp.floor((tt - a) / h)), 0), n - 1)
    A = mp.matrix(3, 3)
    for c, m in enumerate((k - 2, k - 1, k)):
        P1, Q1 = phi(fam, kw, X[m + 3], 0), phi(fam, kw, X[m + 3], 1)
        D = _cross(phi(fam, kw, X[m + 4], 0), phi(fam, kw, X[m + 4], 1))
        al = sum(D[i] * P1[i] for i in range(3)) / sum(D[i] * Q1[i] for i in range(3))
        for r in range(3):
            A[r, c] = P1[r] - al * Q1[r]
    return k, mp.lu_solve(A, phi(fam, kw, tt, d))


def ref_ds(fam, kw, lib, n, tt, d, eta=mp.mpf("1e-20")):
    up = {k: mp.mpf(v) for k, v in kw.items()}
    dn = {k: mp.mpf(v) for k, v in kw.items()}
    if lib == "kappa":
        up["p"] += eta
        dn["p"] -= eta
    else:
        up[lib] += eta
        dn[lib] -= eta
    k, wu = omega(fam, up, n, tt, d)
    _, wd = omega(fam, dn, n, tt, d)
    return k, [(wu[i] - wd[i]) / (2 * eta) for i in range(3)]
