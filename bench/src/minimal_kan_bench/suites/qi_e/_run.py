"""One EQ1 training run (port of run_eq1.group / run_eq1.run; parts a, a-rankdef, c)."""
from __future__ import annotations

import math

import torch

from ._core import DT, VARS, Cell, setup, spectrum, train

_bas, _grp = {}, {}


def bas(gen, n):
    if (gen, n) not in _bas:
        _bas[(gen, n)] = setup(gen, n)
    return _bas[(gen, n)]


def group(gen, n, K, sg, f):
    key = (gen, n, K, sg, f)
    if key not in _grp:
        B, L = bas(gen, n)
        cl, V = Cell(B, f, n, K, sg, 1), {}
        sv = torch.linalg.svdvals(cl.G)   # A-19: numerical rank of G, threshold 1e-10 * smax
        cl.rank = int((sv > 1e-10 * sv[0]).sum())
        for var, (Lam, A) in L.items():
            H = Lam.T @ cl.G @ Lam
            V[var] = (Lam, A, torch.linalg.pinv(Lam), H, Lam.T @ cl.b) + spectrum(H)
        _grp[key] = cl, V
    return _grp[key]


def metrics(cell, var, Lam, A, v, Lp=None):
    c = Lam @ v
    r = dict(E=cell.err(c), E_deriv=cell.err(c, 1), dist=cell.dist(c), val=cell.val(c),
             d_rel=None, delta_nod=None, ker_proj=None)
    if A is not None:
        w, nv, ni = A @ c - v, v.norm().item(), v.abs().max().item()
        if ni > 0:
            r["delta_nod"] = w.abs().max().item() / ni
            if var != "schoenberg":
                r["d_rel"] = w.norm().item() / nv
        if Lp is not None:
            r["ker_proj"] = (v - Lp @ c).norm().item()
    return r


def run(gen, f, var, n, K, sg, opt, mode, seed, q, steps=20000, doubled=False):
    """Former run_eq1.run for the setting (n, K, sigma, opt, init mode/seed, eta factor q)."""
    cl, V = group(gen, n, K, sg, f)
    Lam, A, Lp, H, g, lm, lmin = V[var]
    eta = None if opt == "adam" else q * 2 / (max(V[u][5] for u in VARS) if opt == "gd_common" else lm)
    v0 = None
    if mode == "B":
        gen_ = torch.Generator().manual_seed(seed)
        v0 = Lp @ (1e-2 * torch.randn(Lam.shape[0], dtype=DT, generator=gen_))
    ref = cR = None
    if cl.K < cl.B.shape[1] or cl.rank < cl.B.shape[1]:   # A-19: implicit GD limit (Q5-a)
        Gv = cl.B @ Lam
        Gp = torch.linalg.pinv(Gv, rtol=1e-5)
        cR = Lam @ (Gp @ cl.y)
        ref = cR if v0 is None else Lam @ (Gp @ cl.y + v0 - Gp @ (Gv @ v0))
    v, st = train(cl, Lam, H, g, opt, eta, steps, v0, ref=ref)
    r = dict(generator=gen, target=f, n=n, N=Lam.shape[0], M=Lam.shape[1], variant=var, K=cl.K,
             K_val=cl.Kv, data_seed=cl.data_seed, noise_seed=1, sigma=sg, optimizer=opt, eta=eta,
             eta_factor=q, init_mode=mode, init_seed=seed, reg="none", lambda_max=lm,
             lambda_min_pos=lmin, E_lsq=cl.E_lsq, budget_doubled=doubled, **st,
             **metrics(cl, var, Lam, A, v, Lp))
    r.update(rank_G=cl.rank, ref_kind="c_lsq" if ref is None else "c_R" if v0 is None else "c_R+ker")
    if ref is not None:
        r.update(E_cmin=cl.E_lsq, E_cR=cl.err(cR), E_ref=cl.err(ref), dist_cR=cl.dist(Lam @ v, cR),
                 dist_cmin=r["dist"], dist=cl.dist(Lam @ v, ref))
    return r
