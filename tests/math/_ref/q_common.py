#!/usr/bin/env python3
"""General quadratic minimal-spline basis (direction Q).

Implementation independent of src/minimal_spline_basis.py, using formulas thm:repr (ia):
d_j = phi_j x phi'_j, a_j = phi_{j+1} - (d_{j+2}.phi_{j+1})/(d_{j+2}.phi'_{j+1}) phi'_{j+1}.
Supports float (math), mpmath (mp), and Fraction ('B' only).
Knots: a list x of length n+5, x[i+2] = x_i, i=-2..n+2. Basis omega_j, j=-2..n-1,
column j+2. For shift-invariant spaces (B,T,H), evaluation uses
the local coordinate u=t-x_k (normalized systems, rem:limit-case new-01).
"""
import math
from fractions import Fraction


class Gen:
    """kind: 'B' (1,u,u^2); 'T' (1,sin gu/g,2sin^2(gu/2)/g^2);
    'H' (1,sh ku/k,2sh^2(ku/2)/k^2); 'HPQ' (1,sh pt,ch qt) -- without a shift."""

    def __init__(self, kind, par=None, M=math):
        self.kind, self.par, M_ = kind, par, M
        self.M = M_
        self.shift = kind in ('B', 'T', 'H')

    def phi(self, u, d=0):
        k, M, g = self.kind, self.M, self.par
        if k == 'B':
            return [(1, u, u * u), (0, 1, 2 * u), (0, 0, 2)][d]
        if k == 'T':
            s, c = M.sin(g * u), M.cos(g * u)
            sh = M.sin(g * u / 2)
            return [(1, s / g, 2 * sh * sh / g ** 2), (0, c, s / g),
                    (0, -g * s, c)][d]
        if k == 'H':
            s, c = M.sinh(g * u), M.cosh(g * u)
            sh = M.sinh(g * u / 2)
            return [(1, s / g, 2 * sh * sh / g ** 2), (0, c, s / g),
                    (0, g * s, c)][d]
        if k == 'HPQ':
            p, q = g
            return [(1, M.sinh(p * u), M.cosh(q * u)),
                    (0, p * M.cosh(p * u), q * M.sinh(q * u)),
                    (0, p * p * M.sinh(p * u), q * q * M.cosh(q * u))][d]
        raise ValueError(k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


class Basis:
    def __init__(self, x, gen):
        self.x, self.g = list(x), gen
        self.n = len(x) - 5
        self.N = self.n + 2
        self._cache = {}

    def X(self, i):
        return self.x[i + 2]

    def cell(self, k):
        if k in self._cache:
            return self._cache[k]
        g = self.g
        s = self.X(k) if g.shift else 0
        P, Q, D = {}, {}, {}
        for i in range(k - 1, k + 3):
            P[i] = g.phi(self.X(i) - s, 0)
            Q[i] = g.phi(self.X(i) - s, 1)
            D[i] = cross(P[i], Q[i])
        a = {}
        for m in (k - 2, k - 1, k):
            al = dot(D[m + 2], P[m + 1]) / dot(D[m + 2], Q[m + 1])
            a[m] = tuple(P[m + 1][r] - al * Q[m + 1][r] for r in range(3))
        self._cache[k] = (s, D, a)
        return self._cache[k]

    def find(self, t):
        n = self.n
        if t >= self.X(n):
            return n - 1
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.X(mid) <= t:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def local(self, t, d=0, k=None):
        """(k, [w_{k-2}, w_{k-1}, w_k]) -- values/derivatives on grid interval k."""
        if k is None:
            k = self.find(t)
        s, D, a = self.cell(k)
        v = self.g.phi(t - s, d)
        wk = dot(D[k], v) / dot(D[k], a[k])
        wkm1 = (dot(D[k - 1], v) / dot(D[k - 1], a[k - 1])
                - dot(D[k - 1], a[k]) / dot(D[k - 1], a[k - 1]) * wk)
        wkm2 = dot(D[k + 1], v) / dot(D[k + 1], a[k - 2])
        return k, [wkm2, wkm1, wk]

    def row(self, t, d=0, zero=0):
        r = [zero] * self.N
        k, w = self.local(t, d)
        for i in range(3):
            r[k - 2 + i + 2] = w[i]
        return r

    def matrix(self, pts, d=0, zero=0):
        return [self.row(t, d, zero) for t in pts]

    def chain(self, k):
        """Chain of vectors a_j (in the frame of grid interval k): coefficients reproducing phi."""
        return self.cell(k)[2]


def grid(n, a=-1.0, b=1.0, kind='uniform', mu=1.5, seed=0, M=float):
    """Knots x_{-2..n+2}: external knots continue the first and last steps (specification v3 §4.3)."""
    import random
    if kind == 'uniform':
        h = [1.0] * n
    else:
        rnd = random.Random(seed)
        h = [1.0]
        for _ in range(n - 1):
            h.append(h[-1] * mu ** rnd.uniform(-1, 1))
    tot = sum(h)
    h = [M(hi * (b - a) / tot) for hi in h]
    xs = [M(a)]
    for hi in h:
        xs.append(xs[-1] + hi)
    xs[-1] = M(b)
    h0, hl = xs[1] - xs[0], xs[-1] - xs[-2]
    return [xs[0] - 2 * h0, xs[0] - h0] + xs + [xs[-1] + hl, xs[-1] + 2 * hl]


def frac_grid(n, kind='uniform', seed=0):
    """Rational grid on [0,n] (for exact arithmetic with 'B')."""
    import random
    rnd = random.Random(seed)
    if kind == 'uniform':
        h = [Fraction(1)] * n
    else:
        h = [Fraction(rnd.randint(2, 5), rnd.randint(2, 5)) for _ in range(n)]
    xs = [Fraction(0)]
    for hi in h:
        xs.append(xs[-1] + hi)
    return [-2 * h[0], -h[0]] + xs + [xs[-1] + h[-1], xs[-1] + 2 * h[-1]]


def inv_exact(A):
    """Exact Gaussian elimination to invert a matrix of Fraction values."""
    N = len(A)
    M = [list(r) + [Fraction(int(i == j)) for j in range(N)]
         for i, r in enumerate(A)]
    for c in range(N):
        p = next(r for r in range(c, N) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [v / pv for v in M[c]]
        for r in range(N):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [vr - f * vc for vr, vc in zip(M[r], M[c])]
    return [row[N:] for row in M]
