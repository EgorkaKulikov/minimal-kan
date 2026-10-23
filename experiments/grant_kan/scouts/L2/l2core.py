"""Scout L2 core (robust interval-median selection criterion; scoutL2-rule.md). Copy of scout L core: targets with an interior switch, noisy selection (mode-L 10+6), outside-error metrics.

Rule: papers/grant-kan/paper-ml/results/scouts/scoutL-rule.md (written before computing).
No src/ changes: reuses grant_bench.modeL12 (fit, _stage logic re-implemented for noisy data),
modeL12_cfg (methods, configurations, admissibility), additive12 (design, errors).
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from grant_bench import additive12 as A
from grant_bench import modeL12 as M
from grant_bench import modeL12_cfg as C

C0 = 0.3137
MU = 1.0
OMEGAS = (3.827, 8.526, 15.4)
SIGMA = 1e-3
P_GRID = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384)
METHODS = ("phi_hat", "B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")
DELTAS = (0.05, 0.1, 0.2)
SEL_SEEDS = (101, 102, 103)
FINAL_SEEDS = (1, 2, 3, 4, 5)


def _H(x):
    return (x > C0).astype(np.float64)


def raw_target(name: str, w: float):
    if name == "T1":
        return lambda x: np.sin(w * np.abs(x - C0))
    if name == "T2":
        return lambda x: np.sin(w * x) + _H(x)
    if name == "T3":
        return lambda x: np.exp(-MU * (x + 1.0)) * np.sin(w * x) + 0.5 * _H(x)
    if name == "T4":
        return lambda x: np.sin(w * x) + 0.5 * np.abs(x - C0)
    if name == "T5":
        return lambda x: np.sin(w * x)
    raise ValueError(name)


class Target:
    def __init__(self, name: str, w: float):
        self.name, self.w = name, w
        if name == "A2":
            f1 = lambda x: np.sin(8.526 * x)
            f2 = lambda x: np.abs(x - C0)
            self.dim = 2
            self.raw = lambda X: f1(X[:, 0]) + f2(X[:, 1])
            g = np.linspace(-1, 1, 801)
            a, b = np.meshgrid(g, g, indexing="ij")
            self.scale = float(np.max(np.abs(self.raw(np.stack([a.ravel(), b.ravel()], 1)))))
        else:
            self.dim = 1
            r = raw_target(name, w)
            self.raw = lambda X: r(X[:, 0])
            self.scale = float(np.max(np.abs(r(np.linspace(-1, 1, 40001)))))

    def __call__(self, X):
        return self.raw(np.atleast_2d(X)) / self.scale

    def sample(self, n: int, seed: int, noise: bool = True):
        rng = np.random.default_rng(seed)
        X = rng.uniform(-1.0, 1.0, size=(n, self.dim))
        y = self(X)
        if noise:
            y = y + SIGMA * np.random.default_rng(seed + 7_000_000).standard_normal(n)
        return X, y

    def sw_coord(self) -> int:
        return 1 if self.dim == 2 else 0


def p_grid(dim: int) -> List[int]:
    return [P * dim for P in P_GRID]


NBIN1 = 20  # robust criterion (scoutL2-rule.md): 20 bins in 1-D, 5 x 5 tiles in 2-D
NBIN2 = 5


def robust_crit(r: np.ndarray, X: np.ndarray) -> float:
    """sqrt(median over bins with >= 3 points of the mean squared residual)."""
    if X.shape[1] == 1:
        idx = np.clip(((X[:, 0] + 1.0) / 2.0 * NBIN1).astype(int), 0, NBIN1 - 1)
    else:
        i = np.clip(((X[:, 0] + 1.0) / 2.0 * NBIN2).astype(int), 0, NBIN2 - 1)
        j = np.clip(((X[:, 1] + 1.0) / 2.0 * NBIN2).astype(int), 0, NBIN2 - 1)
        idx = i * NBIN2 + j
    ms = [float(np.mean(r[idx == b] ** 2)) for b in np.unique(idx) if np.sum(idx == b) >= 3]
    return float(np.sqrt(np.median(ms)))


def _val(cfgs, K, data):
    errs = []
    for (Xtr, ytr, Xva, yva) in data:
        try:
            f = M.fit(cfgs, K, Xtr, ytr, cond=False)[0]
            e = robust_crit(f.predict(Xva) - yva, Xva)
        except (np.linalg.LinAlgError, ValueError, RuntimeError, FloatingPointError):
            e = math.nan
        errs.append(e if math.isfinite(e) else math.inf)
    return float(np.median(errs))


def _stage(cands, cur, i, K, data):
    best = None
    for c in cands:
        if not C.admissible(c, K):
            continue
        trial = list(cur)
        trial[i] = c
        v = _val(trial, K, data)
        if best is None or v < best[0]:
            best = (v, c)
    return best


def select(method: str, tgt: Target, P: int):
    """Equal 10 + 6 selection (mode L scheme) on NOISY training/validation data."""
    K = C.K_for_budget(method, P, tgt.dim)
    if K is None:
        return None
    data = []
    for s in SEL_SEEDS:
        Xtr, ytr = tgt.sample(M.n_tr(P), 1000 * s + 1)
        Xva, yva = tgt.sample(M.n_va(P), 1000 * s + 2)
        data.append((Xtr, ytr, Xva, yva))
    s1 = C.stage1(method)
    if tgt.dim == 1:
        b1 = _stage(s1, [s1[0]], 0, K, data)
        if b1 is None:
            return None
        b2 = _stage(C.stage2(method, b1[1]), [b1[1]], 0, K, data)
        best = min([b1] + ([b2] if b2 else []), key=lambda x: x[0])
        chosen = [best[1]]
    else:
        common = None
        for c in s1:
            if C.admissible(c, K):
                v = _val([c] * tgt.dim, K, data)
                if common is None or v < common[0]:
                    common = (v, c)
        if common is None:
            return None
        chosen, crit = [common[1]] * tgt.dim, common[0]
        for i in range(tgt.dim):
            b1 = _stage(s1, chosen, i, K, data)
            b2 = _stage(C.stage2(method, b1[1]), chosen, i, K, data) if b1 else None
            for b in (b1, b2):
                if b and b[0] < crit:
                    crit = b[0]
                    chosen = list(chosen)
                    chosen[i] = b[1]
    return {"K": K, "chosen": chosen, "desc": [C.describe(c) for c in chosen]}


def test_points(dim: int, P: int):
    n = max(4000, 8 * P)
    if dim == 1:
        return np.linspace(-1.0, 1.0, n)[:, None]
    m = int(math.ceil(math.sqrt(n)))
    g = np.linspace(-1.0, 1.0, m)
    a, b = np.meshgrid(g, g, indexing="ij")
    return np.stack([a.ravel(), b.ravel()], axis=1)


def metrics(f, tgt: Target, Xte, yte) -> Dict[str, float]:
    r = f.predict(Xte) - yte
    out = {"rmse": float(np.sqrt(np.mean(r * r))), "linf": float(np.max(np.abs(r)))}
    d = np.abs(Xte[:, tgt.sw_coord()] - C0)
    for de in DELTAS:
        m = d > de
        out[f"rmse_out{de}"] = float(np.sqrt(np.mean(r[m] ** 2)))
        out[f"linf_out{de}"] = float(np.max(np.abs(r[m])))
    return out


def final(tgt: Target, P: int, sel: Dict) -> List[Dict]:
    Xte = test_points(tgt.dim, P)
    yte = tgt(Xte)
    rows = []
    for s in FINAL_SEEDS:
        for noise in (True, False):
            X, y = tgt.sample(M.n_tr(P) + M.n_va(P), 1000 * s + 1, noise=noise)
            try:
                f = M.fit(sel["chosen"], sel["K"], X, y, cond=False)[0]
                row = metrics(f, tgt, Xte, yte)
                row.update({"seed": s, "noise": noise, "P": f.P, "status": "ok"})
            except (np.linalg.LinAlgError, ValueError, RuntimeError, FloatingPointError) as ex:
                row = {"seed": s, "noise": noise, "status": f"fail {type(ex).__name__}"}
            rows.append(row)
    return rows
