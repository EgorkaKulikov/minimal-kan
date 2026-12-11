"""Setup and training with checkpoints of the kan2 network comparisons (former experiments/kan2/scripts
ec2_common.py setup/err/tau and run_ec2.py train/run_seed).

Adam 3000 full-batch steps (lr 1e-3) + exactly 25 LBFGS step calls (ES5 protocol, common.pde_train constants);
E_test checkpoints every 50 Adam steps and after every LBFGS call; S_tol = first checkpoint with E <= tau
(s_adam, k_lbfgs). Step times (t_train, t_wall) are recorded but never compared (timing goes to timing_e).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from ...common import pde_models as M
from ...common import pde_train as T5
from ...common.pde_problems import DT, N_TR, SEED_DATA, Problem
from . import _nets as N
from . import _targets as G

EVERY = 50
CFG1 = {"f2e2": "f2:0.01", "ET15": "ET:1,5", "EP27": "EP:2,7"}       # [1,1]
CFG2 = {"P1k2": ("P1", 2), "P2m2": ("P2", 2)}                        # [2,R,1], ES5 targets
TAU2 = {"P1k2": 2 * 2.79e-4, "P2m2": 2 * 4.44e-3}                    # A-26: ES5-summary.txt:L77, :L80
VAR1 = ["B", "theta", "interp", "spec", "spec_hat", "CB3", "CHEB", "RBF", "FOURIER"]
VAR2 = ["B", "theta", "interp", "spec", "CB3", "CHEB", "RBF", "FOURIER", "mlp"]
SEEDS = {1: [1, 2, 3], 2: list(range(1, 11))}                       # A-11


def ec1_path(raw_dir, tag, hat=False):
    return os.path.join(raw_dir, "EC1-%s%s.json" % (tag, "-hat" if hat else ""))


def _ec1(raw_dir, tag, hat=False):
    with open(ec1_path(raw_dir, tag, hat)) as fh:
        return json.load(fh)["pairs"]


def theta_hat(raw_dir, tag):
    """theta-hat of EC1 (frozen): record N = 12 of EC1-<tag>-hat.json (former raw, read in place)."""
    return [r for r in _ec1(raw_dir, tag, True)[0]["records"] if r["N"] == 12][0]["th"]


def tau1(raw_dir, tag):
    """A-29 (g), ml-7: max(2 min E_lsq(N_par = 12), 1e-12) over non-oracle EC1 variants."""
    ps = _ec1(raw_dir, tag) + (_ec1(raw_dir, tag, True) if tag.startswith("f2") else [])
    src = {p["par"]: r["E"] for p in ps if p["par"] in ("B", "CB3", "CHEB", "RBF", "FOURIER", "spec_hat")
           for r in p["records"] if r["N"] == 12 and not r["aux"]}
    return max(2 * min(src.values()), 1e-12), src


def setup(cfg, raw_dir):
    if cfg in CFG1:
        Tg = G.target(CFG1[cfg])
        a, b = Tg["a"], Tg["b"]
        t = a + (b - a) * torch.rand(N_TR, generator=torch.Generator().manual_seed(SEED_DATA), dtype=DT)
        tt = torch.as_tensor(G.grids_for(Tg)[1], dtype=DT)

        def f(x):
            return torch.as_tensor(np.asarray(Tg["f"](x.numpy()), float), dtype=DT)
        tau, src = tau1(raw_dir, cfg)
        return dict(cfg=cfg, d=1, T=Tg, Xtr=t[:, None], ytr=f(t), Xte=tt[:, None], yte=f(tt), tau=tau,
                    tau_src=src)
    pb = Problem(*CFG2[cfg])
    assert pb.R == 1 and M.N1 == M.N2 == 6, "A-31 (c): R, n as in ES5"
    Xtr, Xte = pb.train_points(), pb.test_grid()
    return dict(cfg=cfg, d=2, pb=pb, Xtr=Xtr, ytr=pb.u(Xtr), Xte=Xte, yte=pb.u(Xte),
                lohi=M.interval2(pb, Xtr), tau=TAU2[cfg], tau_src="A-26")


def err(net, S):
    with torch.no_grad():
        return float(torch.linalg.norm(net(S["Xte"]).reshape(-1) - S["yte"]) / torch.linalg.norm(S["yte"]))


def train(net, S):
    X, y, cp, s, tt = S["Xtr"], S["ytr"], [], None, 0.0

    def loss():
        return torch.mean((net(X).reshape(-1) - y) ** 2)

    def check(stage, k):
        nonlocal s
        e = err(net, S)
        cp.append([stage, k, e])
        if s is None and e <= S["tau"]:
            s = (k, 0) if stage == "adam" else (T5.ADAM_STEPS, k)
        return math.isfinite(e)
    opt = torch.optim.Adam(net.parameters(), lr=T5.ADAM_LR)
    for k in range(1, T5.ADAM_STEPS + 1):
        t0 = time.perf_counter()
        opt.zero_grad()
        loss().backward()
        opt.step()
        tt += time.perf_counter() - t0
        if k % EVERY == 0 and not check("adam", k):
            return cp, s, tt, "nan"
    opt = torch.optim.LBFGS(net.parameters(), **T5.LBFGS_KW)

    def closure():
        opt.zero_grad()
        lv = loss()
        lv.backward()
        return lv
    for k in range(1, T5.LBFGS_CALLS + 1):
        t0 = time.perf_counter()
        opt.step(closure)
        tt += time.perf_counter() - t0
        if not check("lbfgs", k):
            return cp, s, tt, "nan"
    return cp, s, tt, "ok"


def run_seed(S, var, seed, th_hat=None, scale=1.0):
    """One record in the former raw format (run_ec2.run_seed)."""
    t0, er, npar, e0 = time.time(), None, None, None
    try:
        net = N.build(S, var, seed, th_hat, scale)
        npar, e0 = N.n_params(net), err(net, S)
        cp, s, tt, st = train(net, S)
    except Exception as ex:                                # noqa: BLE001
        cp, s, tt, st, er = [], None, None, "error", repr(ex)
    E = cp[-1][2] if cp else math.nan
    return dict(seed=seed, E=E, E_init=e0, status=st, fail=st != "ok" or not E < N.FAIL, error=er,
                reached=s is not None, s_adam=s and s[0], k_lbfgs=s and s[1], n_params=npar, t_train=tt,
                t_wall=time.time() - t0, checkpoints=cp)
