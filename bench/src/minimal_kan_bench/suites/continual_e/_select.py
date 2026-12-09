"""Selection of the continual-learning suite (former t13select.py, verbatim except imports).

T-ML-13 selection (space on task 1; buffer B and EWC lambda on tasks 1-2; ms-oracle on all tasks).

All criteria use VALIDATION data only (run_sequence(..., need_test=False)); ties are resolved by the
declared rules of T-ML-13-p3 (smaller B; smaller lambda; stage order). Equal scheme 10 + 6 for every
KAN base (modeL12_cfg.stage1/stage2); MLP: depth x activation (16), width by parameter count.
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from ...lsq import configs as C
from . import _core as T

KAN_METHODS = ("phi_hat", "B", "bspl3", "cheb", "fourier_per", "rbf")
GLOBAL = ("cheb", "fourier_per", "rbf", "mlp")      # H1 / H2 competitors
LOCAL = ("B", "bspl3")                               # H1-lok
MLP_GRID = [{"kind": "mlp", "depth": d, "act": a}
            for d, a in itertools.product((1, 2, 3, 4), ("tanh", "silu", "relu", "gelu"))]
SEL_SEEDS = (1, 2, 3)


def kan_params(widths: Sequence[int], K: int) -> int:
    return T.n_params(T.KAN(widths, T.B_REF, K))


def model_factory(method: str, cfg: Dict, widths: Sequence[int], K: int) -> Callable:
    if method == "mlp":
        w = T.mlp_width(widths[0], cfg["depth"], kan_params(widths, K))
        return lambda: T.MLP(widths[0], cfg["depth"], w, cfg["act"])
    return lambda: T.KAN(widths, cfg, K)


def _median_crit(method, cfg, cell, lr, n_tasks, variant="naive", B=0, lam=0.0, steps=T.STEPS,
                 seeds=SEL_SEEDS) -> Tuple[float, bool]:
    vals, div = [], False
    for s in seeds:
        tasks = cell["tasks"](s)
        seq = T.run_sequence(model_factory(method, cfg, cell["widths"], cell["K"]), tasks, lr,
                             variant, B=B, lam=lam, n_tasks=n_tasks, seed=s, steps=steps,
                             need_test=False)
        div = div or seq["diverged"]
        vals.append(T.val_criterion(seq) if not seq["diverged"] else np.inf)
    return float(np.median(vals)), div


def mlp_admissible(cfg: Dict, widths: Sequence[int], K: int) -> bool:
    """Protocol: MLP parameter count within +-10 % of the KAN of the cell; otherwise the architecture
    is inadmissible for this cell (excluded and printed in K_eff, like an inadmissible ms space)."""
    target = kan_params(widths, K)
    w = T.mlp_width(widths[0], cfg["depth"], target)
    return abs(T.mlp_param_count(widths[0], cfg["depth"], w) - target) <= 0.10 * target


def _admissible(method: str, cfg: Dict, cell: Dict) -> bool:
    if method == "mlp":
        return mlp_admissible(cfg, cell["widths"], cell["K"])
    return C.admissible(cfg, cell["K"])


def _finite_candidates(rows):
    return [r for r in rows if r["crit"] is not None and np.isfinite(r["crit"])]


def _best_score(scores):
    valid = [k for k, v in scores.items() if np.isfinite(v)]
    if not valid:
        raise RuntimeError("continual selection: no finite validation score")
    return min(valid, key=lambda k: (scores[k], k))


def select_space(method: str, cell: Dict, lr: float, n_tasks: int = 1, log=None) -> Dict:
    """10 + 6 scheme (MLP: 16 architectures); criterion: median over seeds 1-3 of validation
    log10 RMSE after training n_tasks (1 = space on task 1; 4 = ms-oracle). Ties: earlier config."""
    rows: List[Dict] = []

    def evaluate(cfgs):
        for c in cfgs:
            if not _admissible(method, c, cell):
                rows.append({"cfg": c, "crit": None, "admissible": False})
                continue
            crit, div = _median_crit(method, c, cell, lr, n_tasks)
            rows.append({"cfg": c, "crit": crit, "admissible": True, "diverged": div})
            if log:
                log({"stage": "space", "method": method, "n_tasks": n_tasks, "cfg": C.describe(c)
                     if method != "mlp" else str(c), "crit": crit, "diverged": div})

    if method == "mlp":
        evaluate(MLP_GRID)
    else:
        m = "phi_hat" if method == "phi_hat" else method
        evaluate(C.stage1(m))
        ok = _finite_candidates(rows)
        if not ok:
            raise RuntimeError("continual space selection: no finite validation score in stage 1")
        win = min(ok, key=lambda r: r["crit"])["cfg"]
        evaluate(C.stage2(m, win))
    ok = _finite_candidates(rows)
    if not ok:
        raise RuntimeError("continual space selection: no finite validation score")
    best = min(ok, key=lambda r: r["crit"])
    return {"cfg": best["cfg"], "crit": best["crit"], "K_eff": len(ok), "rows": rows}


def select_buffer(method: str, cfg: Dict, cell: Dict, lr: float, log=None) -> Dict:
    """B in {50, 200} on tasks 1 -> 2; tie -> 50."""
    res = {}
    for B in T.BUFFER_GRID:
        res[B], _ = _median_crit(method, cfg, cell, lr, 2, "replay", B=B)
        if log:
            log({"stage": "buffer", "method": method, "B": B, "crit": res[B]})
    best = _best_score(res)
    return {"B": best, "crits": res}


def select_lambda(method: str, cfg: Dict, cell: Dict, lr: float, log=None) -> Dict:
    """lambda in 1e-2 ... 1e6 on tasks 1 -> 2 (one penalty); tie -> smaller lambda."""
    res = {}
    for lam in T.LAMBDA_GRID:
        res[lam], _ = _median_crit(method, cfg, cell, lr, 2, "ewc", lam=lam)
        if log:
            log({"stage": "lambda", "method": method, "lam": lam, "crit": res[lam]})
    best = _best_score(res)
    edge = best in (T.LAMBDA_GRID[0], T.LAMBDA_GRID[-1])
    return {"lam": best, "crits": res, "edge": edge}
