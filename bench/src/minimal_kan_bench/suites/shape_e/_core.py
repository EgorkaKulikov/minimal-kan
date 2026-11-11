"""ES2/ES4 common numerics (former experiments/kan2/scripts/es24_common.py): targets, data splits,
validation loss, S2-b recovery of the analytic form; on minimal_kan.basis / minimal_kan.fit."""
from __future__ import annotations

import math

import numpy as np
import torch

from minimal_kan.basis import ExpPair, ExpTrig, MinimalSplineBasis, TExp
from minimal_kan.fit import lsq

from ..ode_e import _common as C          # shared ODE helpers of suite ode_e (np_, grid, basis, colloc)
from . import _search as ST

DT, CF, SEEDS = torch.float64, np.array([0.3, 1.0, 0.5]), [1, 2, 3, 4, 5]
GRID = {"ET": (np.geomspace(.1, 3, 12), np.geomspace(1, 12, 16)),   # 192 candidates
        "EP": (np.geomspace(.5, 60, 16),) * 2,                       # q>=1.15p: 120
        "TE": (np.geomspace(.5, 5000, 41),)}                         # 41
REF = ((0.25, 11), (0.05, 11))   # STLSQ dictionary refinement: theta_i*(1+w*linspace(-1,1,m))
FAM = {"ET": ExpTrig, "EP": ExpPair, "TE": TExp}


def feasible(fam, th):
    return all(v > 0 for v in th) and not (fam == "EP" and th[1] < 1.15 * th[0])


def search(loss, fam):
    """A-21: log-grid GRID[fam] + local minimization (the only search of the A-22 runs)."""
    return ST.search(loss, fam, GRID[fam], feasible)


def phimat(fam, th, t, d=0):
    g = FAM[fam](*map(float, th))
    return C.np_(g.phi(torch.as_tensor(np.asarray(t, float), dtype=DT), d))


def target(fam, th, a, b):
    """f = alpha . phi(t; th), alpha = CF/||CF.phi||_inf (200001 points): ||f||_inf = 1."""
    al = CF / np.abs(phimat(fam, th, np.linspace(a, b, 200001)) @ CF).max()
    return dict(fam=fam, th=np.array(th, float), al=al, a=a, b=b,
                f=lambda t: phimat(fam, th, t) @ al, df=lambda t: phimat(fam, th, t, 1) @ al)


def data(f, a, b, K, sig, seed, scale=1.0):
    """K uniform random points, noise sig*scale*N(0,1); split 60/20/20 (fit/val/test)."""
    r = np.random.default_rng(seed)
    t = r.uniform(a, b, K)
    y = f(t) + sig * scale * r.standard_normal(K)
    p, i1, i2 = r.permutation(K), int(.6 * K), int(.8 * K)
    return [(t[q], y[q]) for q in (p[:i1], p[i1:i2], p[i2:])]


def mk_plain(fam, x):
    return lambda th: MinimalSplineBasis(x, FAM[fam](*map(float, th)))


def val_loss(mk, fit, val):
    def L(th):
        B = mk(th)
        c, _ = lsq.fit_edge(B, *fit)
        return lsq.rel_l2(lsq.evaluate(B, c, val[0]), val[1])[0]
    return L


def s2b(B, c, fam, th):
    """S2-b: on I_k c[k:k+3] = A_k beta_k, alpha_k = M_k beta_k (shift invariance), median over k.
    TE (NaN fix, former ES2-TE-nan-diag.txt): joint system over all k in the global frame,
    D_k = M_k^{-1} = diag-like with e^{-lam o_k}, no e^{+lam o_k} overflow."""
    A, o = (C.np_(v) for v in B.chain_columns())
    c, T = C.np_(c), np.linspace(B.a, B.b, 7)
    P = phimat(fam, th, T)
    al, sm = [], []
    if fam == "TE":
        lam = float(th[0])
        D = [np.array([[1., ok, 0.], [0., 1., 0.], [0., 0., math.exp(-lam * ok)]]) for ok in o]
        sm = [np.linalg.svd(Ak, compute_uv=False)[-1] for Ak in A]
        G = np.vstack([A[k] @ D[k] for k in range(A.shape[0])])
        rhs = np.concatenate([c[k:k + 3] for k in range(A.shape[0])])
        return np.linalg.lstsq(G, rhs, rcond=None)[0], float(min(sm))
    for k in range(A.shape[0]):
        Mk = np.linalg.lstsq(P, phimat(fam, th, T - o[k]), rcond=None)[0]
        al.append(Mk @ np.linalg.solve(A[k], c[k:k + 3]))
        sm.append(np.linalg.svd(A[k], compute_uv=False)[-1])
    return np.median(np.array(al), 0), float(min(sm))


def formula_metrics(Tg, fam, th, al, test):
    td = np.linspace(Tg["a"], Tg["b"], 2001)
    return dict(al=al.tolist(),
                e_al=float(np.linalg.norm(al - Tg["al"]) / np.linalg.norm(Tg["al"])),
                e_al_max=float(np.abs(al / Tg["al"] - 1).max()),
                E_test=lsq.rel_l2(phimat(fam, th, test[0]) @ al, Tg["f"](test[0]))[0],
                E_dense=lsq.rel_l2(phimat(fam, th, td) @ al, Tg["f"](td))[0],
                E_d1=lsq.rel_l2(phimat(fam, th, td, 1) @ al, Tg["df"](td))[0])


def recover(Tg, x, parts):
    fam, (fit, val, test) = Tg["fam"], parts
    mk = mk_plain(fam, x)
    Lv = val_loss(mk, fit, val)
    th, v, nev = search(Lv, fam)
    B = mk(th)
    c, _ = lsq.fit_edge(B, *fit)
    a_s, smin = s2b(B, c, fam, th)
    a_d = np.linalg.lstsq(phimat(fam, th, fit[0]), fit[1], rcond=None)[0]
    eth = np.abs(th / Tg["th"] - 1)
    r = dict(th=th.tolist(), val_err=v, n_eval=nev, smin_A=smin, e_th=eth.tolist(),
             **ST.quality(Lv, v, Tg["th"]),
             E_spline_test=lsq.rel_l2(lsq.evaluate(B, c, test[0]), Tg["f"](test[0]))[0])
    for nm, al in (("s2b", a_s), ("dir", a_d)):
        m = formula_metrics(Tg, fam, th, al, test)
        m["recovered"] = bool(eth.max() < .05 and m["e_al_max"] < .05)
        r[nm] = m
    return r
