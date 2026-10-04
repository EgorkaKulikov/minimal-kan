# -*- coding: utf-8 -*-
"""QI-proj nondegeneracy, revision r1 (audit R1-R3). Checks: Wronskians of families (sympy),
d, D_i, G_k for B; zero of W for H_{p,q}, |p|>|q|; T_gamma = P*ET(0,gamma) gives identical omega
(library); sign of det M_j along the convex admissible set (random grids, B/E/tE/ET/T).
Out: experiments/raw/kan2/proofs/qi_proj_nondeg_r1.txt"""
import sys, os, math, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4))  # repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, sympy as sp, mpmath as mp
OUT = []; T0 = time.time()
def P(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); OUT.append(s)
t, p, q, l, a, b, g = sp.symbols('t p q lambda alpha beta gamma', real=True)
F = {"B": (t, t**2), "E": (sp.exp(-p*t), sp.exp(-q*t)), "tE": (t, sp.exp(-l*t)),
     "ET": (sp.exp(-a*t)*sp.cos(b*t), sp.exp(-a*t)*sp.sin(b*t)), "T": (sp.sin(g*t), sp.cos(g*t)),
     "H": (sp.sinh(p*t), sp.cosh(q*t))}
for k, (r, s) in F.items():
    W = sp.simplify(sp.diff(r, t)*sp.diff(s, t, 2) - sp.diff(s, t)*sp.diff(r, t, 2))
    P(f"[W] {k}: W = {sp.factor(W)}")
WH = sp.diff(F["H"][0], t)*sp.diff(F["H"][1], t, 2) - sp.diff(F["H"][1], t)*sp.diff(F["H"][0], t, 2)
P("[W] H check vs pq(q ch ch - p sh sh):", sp.simplify(WH - p*q*(q*sp.cosh(p*t)*sp.cosh(q*t) - p*sp.sinh(p*t)*sp.sinh(q*t))))
for pv, qv in ((2, 1), (3, 1), (1, 2), (1, 1), (-2, 1)):
    f = lambda x: mp.tanh(pv*x)*mp.tanh(qv*x) - mp.mpf(qv)/pv
    xs = [mp.mpf(i)/50 for i in range(1, 500)]; roots = [mp.findroot(f, (u, u+mp.mpf(1)/50), solver='anderson') for u in xs if f(u)*f(u+mp.mpf(1)/50) < 0]
    P(f"[H] p={pv},q={qv}: zeros of W for t>0: {[mp.nstr(r_, 8) for r_ in roots]}")
x0, x1, x2 = sp.symbols('x0 x1 x2', real=True)
dB = lambda x: sp.Matrix([x**2, -2*x, 1])
phi = lambda x: sp.Matrix([1, x, x**2]); dphi = lambda x: sp.Matrix([0, 1, 2*x])
P("[B] d(s)=phi x phi' :", list(phi(t).cross(dphi(t))), "| D_i=(d_i x d_i+1)_0 =", sp.factor(dB(x0).cross(dB(x1))[0]),
  "| G =", sp.factor(sp.Matrix.hstack(dB(x0), dB(x1), dB(x2)).T.det()))
import torch
torch.set_default_dtype(torch.float64)
from kan2.basis import MinimalSplineBasis
from kan2.generating import Poly, Trig
from kan2.families import ExpPair, TExp, ExpTrig
def tau_of(x):
    xb = 0.5*(x[:-1]+x[1:]); return torch.cat([torch.stack([x[:-1], xb], 1).reshape(-1), x[-1:]])
def grid(sd):
    h = 10.0**np.random.default_rng(sd).uniform(-2, 2, 10); x = np.concatenate([[0.0], np.cumsum(h)]); return torch.tensor(x/x[-1])
mx = 0.0
for sd in range(10):
    x = grid(sd); hm = float((x[1:]-x[:-1]).max()); gm = 0.97*math.pi/hm; tt = torch.linspace(0, 1, 2001)
    A1 = MinimalSplineBasis(x, Trig(gm), check=False).eval(tt).detach().numpy()
    A2 = MinimalSplineBasis(x, ExpTrig(0.0, gm), check=False).eval(tt).detach().numpy()
    mx = max(mx, np.abs(A1-A2).max())
P(f"[T=ET(0,g)] 10 random grids, gamma*hmax=0.97pi: max|omega_T - omega_ET(0,gamma)| on 2001 pts = {mx:.2e}")
def dets(b):
    x, n = b.x, b.n; A = b.eval(tau_of(x)).detach().numpy()
    di = [np.linalg.det(A[np.ix_([2*j, 2*j+1, 2*j+3, 2*j+5, 2*j+6], range(j, j+5))].T) for j in range(0, n-2)]
    de = [np.linalg.det(A[np.ix_([2*k, 2*k+1, 2*k+2], range(k, k+3))].T) for k in range(0, n)]
    return di, de
for name, mk in (("B", lambda hm: Poly()), ("E(1,3)", lambda hm: ExpPair(1., 3.)), ("E(-2,5)", lambda hm: ExpPair(-2., 5.)),
                 ("tE(30)", lambda hm: TExp(30.)), ("ET(.5,.99pi/h)", lambda hm: ExpTrig(.5, .99*math.pi/hm)),
                 ("T(.99pi/h)", lambda hm: Trig(.99*math.pi/hm))):
    pos5 = pos3 = tot = 0; m5 = m3 = 1e300
    for sd in range(30):
        x = grid(sd); hm = float((x[1:]-x[:-1]).max())
        try:
            di, de = dets(MinimalSplineBasis(x, mk(hm), check=False))
        except Exception as ex:
            P(f"[sign] {name} seed {sd}: {type(ex).__name__} {str(ex)[:60]}"); continue
        tot += 1; pos5 += int(min(di) > 0); pos3 += int(min(de) > 0); m5 = min(m5, min(di)); m3 = min(m3, min(de))
    P(f"[sign] {name:15s}: all det M_j>0 on {pos5}/{tot} grids (min {m5:.2e}); all det hatM_k>0 (k=0..n-1) on {pos3}/{tot} (min {m3:.2e})")
P(f"[time] {time.time()-T0:.1f}s")
open(os.path.join(ROOT, "experiments", "raw", "kan2", "proofs", "qi_proj_nondeg_r1.txt"), "w", encoding="utf-8").write("\n".join(OUT)+"\n")
