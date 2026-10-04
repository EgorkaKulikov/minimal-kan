"""mpmath reference for quadratic minimal splines (test oracle).

Definition-level formulas of the first paper, no optimisations:
  d_j = phi(x_j) x phi'(x_j),
  a_j = phi(x_{j+1}) - alpha_j phi'(x_{j+1}),
  alpha_j = (d_{j+2}.phi(x_{j+1})) / (d_{j+2}.phi'(x_{j+1})),
  (omega_{k-2}, omega_{k-1}, omega_k)^{(d)}(t) = [a_{k-2}, a_{k-1}, a_k]^{-1} phi^{(d)}(t)  on I_k
(the three pieces of omega_j are the Cramer ratios on I_j, I_{j+1}, I_{j+2}).
Explicit Cramer (mp.det / lu_solve reject entries ~e^{-1000}).
Outer nodes x_{-1} = 2x_0 - x_1, x_{n+1} = 2x_n - x_{n-1} (h_{-1}=h_0, h_n=h_{n-1}).
Shift-invariant families are evaluated in the frame with origin x_k on I_k
(H with p != q -- global frame). Precision: 50 digits plus the margin
3*s*h_max/ln 10 for the cancellation e^{+-z} in alpha_j (s -- exponential rate).
Nodes are mpf created inside workdps; the point is x_k + u with u = mpf(t) - x_k.
Families: B, T(g), H(p,q), EP(p,q), TE(lam), ET(alpha,beta).
"""
from __future__ import annotations

import math

import mpmath as mp

__all__ = ["phi", "basis_values", "chain_columns_mp"]


def phi(fam, par, s, d):
    """phi^{(d)}(s), d in {0,1}, as a 3-tuple of mpf."""
    if fam == "B":
        return [(1, s, s * s), (0, 1, 2 * s)][d]
    if fam == "T":
        g, = par
        sn, cs = mp.sin(g * s), mp.cos(g * s)
        return [(1, sn, cs), (0, g * cs, -g * sn)][d]
    if fam == "H":
        p, q = par
        return [(1, mp.sinh(p * s), mp.cosh(q * s)),
                (0, p * mp.cosh(p * s), q * mp.sinh(q * s))][d]
    if fam == "EP":
        p, q = par
        ep, eq = mp.exp(-p * s), mp.exp(-q * s)
        return [(1, ep, eq), (0, -p * ep, -q * eq)][d]
    if fam == "TE":
        lam, = par
        e = mp.exp(-lam * s)
        return [(1, s, e), (0, 1, -lam * e)][d]
    if fam == "ET":
        a, b = par
        e = mp.exp(-a * s)
        c, sn = e * mp.cos(b * s), e * mp.sin(b * s)
        return [(1, c, sn), (0, -a * c - b * sn, -a * sn + b * c)][d]
    raise ValueError(fam)


def _rate(fam, par):
    """Exponential growth rate of phi (0 for B, T)."""
    return float(max(par)) if fam in ("H", "EP", "TE", "ET") else 0.0


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _det(a, b, c):
    return _dot(a, _cross(b, c))


def _columns(fam, par, x, k, c):
    """a_{k-2}, a_{k-1}, a_k in the frame with origin c; x[i] <-> x_{i-1}."""
    def col(j):
        s1, s2 = x[j + 2] - c, x[j + 3] - c          # x_{j+1}, x_{j+2}
        f, df = phi(fam, par, s1, 0), phi(fam, par, s1, 1)
        d2 = _cross(phi(fam, par, s2, 0), phi(fam, par, s2, 1))
        al = _dot(d2, f) / _dot(d2, df)
        return tuple(f[i] - al * df[i] for i in range(3))
    return col(k - 2), col(k - 1), col(k)


def chain_columns_mp(fam, par, nodes, dps=50):
    """[(a_{k-2}, a_{k-1}, a_k) for k=0..n-1] as floats, frame origin x_k
    (global frame for H with p != q) -- same frames as MinimalSplineBasis.chain_columns."""
    xf = [float(v) for v in nodes]
    n = len(xf) - 1
    hmax = max(xf[i + 1] - xf[i] for i in range(n))
    extra = int(3.0 * _rate(fam, par) * hmax / math.log(10)) + 10
    out = []
    with mp.workdps(dps + extra):
        x = [mp.mpf(v) for v in xf]
        x = [2 * x[0] - x[1]] + x + [2 * x[n] - x[n - 1]]
        pm = tuple(mp.mpf(float(p)) for p in par)
        shift = not (fam == "H" and float(par[0]) != float(par[1]))
        for k in range(n):
            c = x[k + 1] if shift else mp.mpf(0)
            out.append([[float(v) for v in a] for a in _columns(fam, pm, x, k, c)])
    return out


def basis_values(fam, par, nodes, ks, ts, deriv=0, dps=50, as_float=True):
    """Reference (omega_{k-2}, omega_{k-1}, omega_k)^{(deriv)}(t) for each pair (k, t).

    nodes, ts -- floats (exact binary values are used); ks -- interval indices.
    """
    xf = [float(v) for v in nodes]
    n = len(xf) - 1
    hmax = max(xf[i + 1] - xf[i] for i in range(n))
    extra = int(3.0 * _rate(fam, par) * hmax / math.log(10)) + 10
    out = []
    with mp.workdps(dps + extra):
        x = [mp.mpf(v) for v in xf]
        x = [2 * x[0] - x[1]] + x + [2 * x[n] - x[n - 1]]
        pm = tuple(mp.mpf(float(p)) for p in par)
        shift = not (fam == "H" and float(par[0]) != float(par[1]))
        cache = {}
        for k, t in zip(ks, ts):
            k = int(k)
            if k not in cache:
                c = x[k + 1] if shift else mp.mpf(0)
                cache[k] = (c, _columns(fam, pm, x, k, c))
            c, (a0, a1, a2) = cache[k]
            f = phi(fam, pm, mp.mpf(float(t)) - c, deriv)
            D = _det(a0, a1, a2)
            w = (_det(f, a1, a2) / D, _det(a0, f, a2) / D, _det(a0, a1, f) / D)
            out.append(tuple(float(v) for v in w) if as_float else w)
    return out
