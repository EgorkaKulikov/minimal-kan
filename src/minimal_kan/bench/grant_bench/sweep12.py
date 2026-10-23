"""Space selection and P-sweep for protocol T-ML-12 (parameter efficiency).

Methods are named sets of candidate edge specifications of one kind; for every coordinate the
candidate is chosen by the validation error of the least-squares fit on the training set
("two-stage selection": choose the space by validation, the coefficients by least squares).
In several variables the choice is coordinatewise and cyclic (``sweeps`` passes, start from the
first candidate). The number of least-squares solves spent on the selection is logged for
every method, so that the cost of selecting the space is part of the reported budget.

``p_sweep`` fits every method on a list of parameter budgets P and returns test errors;
``p_eps`` gives the smallest budget of the list reaching a tolerance.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from minimal_kan.bench.grant_bench import additive12 as A
from minimal_kan.bench.grant_bench import edges12 as E
from minimal_kan.bench.grant_bench import targets12 as T

LAM_H_MAX = 2.0   # region |lambda| h <= 2 of the protocols


def _lam_abs(shape: Dict[str, object]) -> float:
    fam = shape.get("family")
    if fam == "T":
        return float(shape["gamma"])
    if fam == "H":
        return float(shape["p"])
    if fam == "EP":
        return max(abs(float(shape["l1"])), abs(float(shape["l2"])))
    if fam == "ET":
        return float(np.hypot(float(shape["mu"]), float(shape["gamma"])))
    return 0.0


def ms_grid(gammas: Iterable[float] = np.arange(1.0, 16.5, 1.0),
            ps: Iterable[float] = (0.5, 1.0, 2.0, 3.0),
            ep_pairs: Iterable = ((-2.0, 1.5), (-1.0, 1.5), (-2.0, 1.0), (-1.0, 1.0), (1.0, 2.0),
                                  (-2.0, -1.0)),
            mus: Iterable[float] = (-1.0, -0.5, 0.5, 1.0),
            et_gammas: Iterable[float] = np.arange(2.0, 16.5, 2.0)) -> List[Dict[str, object]]:
    """Default candidate shapes of minimal-spline edges (family + shape parameter)."""
    g = [{"family": "B"}]
    g += [{"family": "T", "gamma": float(x)} for x in gammas]
    g += [{"family": "H", "p": float(x)} for x in ps]
    g += [{"family": "EP", "l1": float(a), "l2": float(b)} for a, b in ep_pairs]
    g += [{"family": "ET", "mu": float(m), "gamma": float(x)} for m in mus for x in et_gammas]
    return g


def default_methods() -> Dict[str, Dict[str, object]]:
    """kind and candidate shapes of every method (configurable by the protocol)."""
    return {
        "ms_select": {"kind": "ms", "cands": ms_grid()},
        "ms_B": {"kind": "ms", "cands": [{"family": "B"}]},
        "bspl3": {"kind": "bspl", "cands": [{"k": 3}]},
        "fourier": {"kind": "fourier", "cands": [{"period": 4.0}, {"period": 3.0}]},
        "cheb": {"kind": "cheb", "cands": [{}]},
        "rbf": {"kind": "rbf", "cands": [{"width_ratio": 0.5}, {"width_ratio": 1.0},
                                         {"width_ratio": 2.0}]},
    }


def K_for_budget(kind: str, P: int, dim: int, bspl_degree: int = 3) -> Optional[int]:
    """Columns per edge (equal for all coordinates) with n_params <= P; None if infeasible."""
    c = 0 if kind == "rbf" else 1
    k_max = (P - 1) // dim + c
    return E.feasible_K(kind, k_max, bspl_degree)


def _admissible(kind: str, shape: Dict[str, object], K: int) -> bool:
    if kind != "ms":
        return True
    h = 2.0 / (K - 2)
    if _lam_abs(shape) * h > LAM_H_MAX:
        return False
    return E.ms_valid(E.spec("ms", K, **shape))


@dataclass
class Selection:
    specs: List[E.EdgeSpec]
    val_rmse: float
    n_solves: int
    seconds: float
    fit: A.Fit = field(repr=False, default=None)


def select(kind: str, cands: Sequence[Dict[str, object]], K: int, dim: int,
           Xtr, ytr, Xva, yva, sweeps: int = 2) -> Optional[Selection]:
    """Choose one candidate shape per coordinate by validation RMSE of the train LSQ fit."""
    t0 = time.perf_counter()
    deg = 3
    ok = [c for c in cands if _admissible(kind, c, K)]
    if not ok:
        return None
    cur = [ok[0]] * dim
    n_solves, best = 0, None
    passes = 1 if dim == 1 else sweeps
    for _ in range(passes):
        for i in range(dim):
            for c in ok:
                trial = list(cur)
                trial[i] = c
                specs = [E.spec(kind, K, **s) for s in trial]
                f = A.fit(specs, Xtr, ytr)
                n_solves += 1
                e = A.errors(f, Xva, yva)["rmse"]
                if best is None or e < best[0]:
                    best = (e, trial, f)
            cur = best[1]
    return Selection([E.spec(kind, K, **s) for s in best[1]], best[0], n_solves,
                     time.perf_counter() - t0, best[2])


def split(name: str, n_train: int, n_val: int, n_test: int, seed: int):
    """Train / validation / test samples from independent seeds derived from ``seed``."""
    Xtr, ytr = T.sample(name, n_train, 1000 * seed + 1)
    Xva, yva = T.sample(name, n_val, 1000 * seed + 2)
    Xte, yte = T.sample(name, n_test, 1000 * seed + 3)
    return Xtr, ytr, Xva, yva, Xte, yte


def p_sweep(name: str, Ps: Sequence[int], methods: Optional[Dict[str, Dict]] = None,
            seed: int = 0, n_train: int = 2000, n_val: int = 1000, n_test: int = 5000,
            sweeps: int = 2) -> List[Dict[str, object]]:
    """Fit every method for every budget P; one row per (method, P)."""
    methods = methods or default_methods()
    tgt = T.get(name)
    Xtr, ytr, Xva, yva, Xte, yte = split(name, n_train, n_val, n_test, seed)
    rows = []
    for m, cfg in methods.items():
        for P in Ps:
            K = K_for_budget(cfg["kind"], int(P), tgt.dim)
            row = {"target": name, "method": m, "P_budget": int(P), "seed": seed}
            if K is None:
                rows.append({**row, "status": "infeasible"})
                continue
            sel = select(cfg["kind"], cfg["cands"], K, tgt.dim, Xtr, ytr, Xva, yva, sweeps)
            if sel is None:
                rows.append({**row, "K": K, "status": "no admissible candidate"})
                continue
            err = A.errors(sel.fit, Xte, yte)
            rows.append({**row, "status": "ok", "K": K, "P": sel.fit.P,
                         "specs": [s.describe() for s in sel.specs],
                         "test_rmse": err["rmse"], "test_max": err["max"],
                         "test_rel_rmse": err["rel_rmse"], "val_rmse": sel.val_rmse,
                         "rank": sel.fit.rank, "n_solves": sel.n_solves,
                         "t_select": sel.seconds, "t_lsq": sel.fit.t_lsq,
                         "t_forward": A.time_forward(sel.fit, Xte)})
    return rows


def p_eps(rows: Sequence[Dict[str, object]], method: str, eps: float,
          metric: str = "test_rmse") -> Optional[int]:
    """Smallest actual P among the rows of ``method`` with metric <= eps (None: not reached)."""
    ok = [r["P"] for r in rows
          if r.get("method") == method and r.get("status") == "ok" and r[metric] <= eps]
    return min(ok) if ok else None
