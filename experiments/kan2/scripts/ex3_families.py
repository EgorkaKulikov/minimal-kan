# -*- coding: utf-8 -*-
"""EX3 (plan experiment-plan-EX-p5.md, draft): sympy check of exact representations of sepE = e^{-(f+g)}
and comp = sin(f+g) for arbitrary f, g, and of the 2x2 matrix steps of the completeness argument (II).
Run from repo root: python3 experiments/kan2/scripts/ex3_families.py"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
from pathlib import Path
import sympy as sp
OUT = _P.RAW / "probe/EX3-identities.txt"
f, g = sp.symbols("f g", real=True)
a, c, K, mu, phi = sp.symbols("a c K mu phi", positive=True)
p, q = sp.exp(-f), sp.exp(-g)
L = []
def chk(name, lhs, rhs, edges):
    r = sp.simplify(sp.expand(sp.expand_trig(lhs - rhs)))
    r = sp.simplify(sp.powsimp(sp.expand(r), force=True)) if r != 0 else r
    L.append(f"{name}: residual {r} -> {'OK' if r == 0 else 'FAIL'}; edges {edges}")
T = sp.exp(-(f + g))
chk("sepE A", sp.exp(-(f + g)), p * q, "x span{1,f}, t span{1,g}, h=e^{-z}")
chk("sepE Q", ((p + q) ** 2 - (p - q) ** 2) / 4, T, "x span{1,e^-f}, t span{1,e^-g}, h=z^2")
u, v = (c * q + K / q) / 2, (K / q - c * q) / 2
z1, z2 = a * p + u, a * p + v
chk("sepE Q_K^t", (z1 ** 2 - z2 ** 2) / (2 * a * c) - K / (2 * a), T, "x span{1,e^-f}, t span{1,e^-g,e^g}")
u, v = (c * p + K / p) / 2, (K / p - c * p) / 2
z1, z2 = a * q + u, a * q + v
chk("sepE Q_K^x", (z1 ** 2 - z2 ** 2) / (2 * a * c) - K / (2 * a), T, "x span{1,e^-f,e^f}, t span{1,e^-g}")
S = sp.sin(f + g)
chk("comp A", sp.sin(f + g), sp.sin(f) * sp.cos(g) + sp.cos(f) * sp.sin(g), "x span{1,f}, t span{1,g}, h=sin z")
m = sp.sqrt(mu)
P2 = (m * sp.sin(f) + sp.cos(g) / (2 * m)) ** 2 + (m * sp.cos(f) + sp.sin(g) / (2 * m)) ** 2 - mu - 1 / (4 * mu)
chk("comp P2", P2, S, "W=2; x span{1,sin f,cos f}, t span{1,sin g,cos g}, h=z^2")
R = sp.Matrix([[sp.cos(phi), -sp.sin(phi)], [sp.sin(phi), sp.cos(phi)]])
A = m * R; M = sp.Matrix([[0, 1], [1, 0]])
B = (M / 2) * A.inv().T                       # kappa = (1,1): A B^T = M/2
X = sp.Matrix([sp.sin(f), sp.cos(f)]); Y = sp.Matrix([sp.sin(g), sp.cos(g)])
P2r = sum(((A.T * X)[j] + (B.T * Y)[j]) ** 2 for j in range(2)) - mu - 1 / (4 * mu)
chk("comp P2 rotated (A=sqrt(mu)R)", P2r, S, "family in phi, mu")
L.append(f"comp (II): B B^T - I/(4mu) = {sp.simplify(B * B.T - sp.eye(2) / (4 * mu))}; "
         f"A B^T - M/2 = {sp.simplify(A * B.T - M / 2)}")
P4 = ((sp.sin(f) + sp.cos(g)) ** 2 - (sp.sin(f) - sp.cos(g)) ** 2
      + (sp.cos(f) + sp.sin(g)) ** 2 - (sp.cos(f) - sp.sin(g)) ** 2) / 4
chk("comp P4", P4, S, "W=4; same spaces as P2")
def qk(pp, qq, k):                            # Q_K for pp*qq, K-term on the qq side
    uu, vv = (c * qq + k / qq) / 2, (k / qq - c * qq) / 2
    return ((a * pp + uu) ** 2 - (a * pp + vv) ** 2) / (2 * a * c) - k / (2 * a)
K2 = sp.Symbol("K2", positive=True)
chk("comp P_K (K->t, both products)", qk(sp.sin(f), sp.cos(g), K) + qk(sp.cos(f), sp.sin(g), K2), S,
    "W=4; t span{1,sin g,cos g,1/cos g,1/sin g}")
chk("comp P_K (K->x via 1/cos f)", qk(sp.sin(g), sp.cos(f), K2) + qk(sp.sin(f), sp.cos(g), K), S,
    "W=4; x span{1,sin f,cos f,1/cos f}; 1/sin f excluded (f=0 inside)")
Mq = sp.Matrix([[1, 0], [0, 0]]); J = sp.Matrix([[0, 1], [1, 0]])
L.append(f"sepE (II): M J M = {list(Mq * J * Mq)} (=> B k B^T = M (A k A^T)^-1 M/4 = 0 when A invertible)")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("# EX3 identities (sympy %s)\n" % sp.__version__ + "\n".join(L) + "\n", encoding="utf-8")
print(OUT.read_text())
