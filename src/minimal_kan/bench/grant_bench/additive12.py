"""One-layer additive model f(x) = c0 + sum_i g_i(x_i) with linear edges; least squares fit.

Every edge g_i is linear in its coefficients (``edges12``), so the model is linear in all
parameters and is fitted by ``numpy.linalg.lstsq`` in float64 (no optimiser noise). Because every
edge kind except RBF contains the constants, columns are made non-redundant by a global
intercept plus edge columns with the constant removed through centring: for each edge the
column means over the training set are subtracted, so that the design matrix has full column
rank whenever every edge does. The number of parameters reported is P = 1 + sum_i K_i - (number of
edges whose span contains the constants), i.e. the number of free coefficients of the model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from minimal_kan.bench.grant_bench import edges12 as E


def has_const(s: E.EdgeSpec) -> bool:
    """Whether the edge span contains the constants (all kinds except RBF)."""
    return s.kind != "rbf"


def n_params(specs: Sequence[E.EdgeSpec]) -> int:
    return 1 + sum(s.K - (1 if has_const(s) else 0) for s in specs)


@dataclass
class Fit:
    specs: List[E.EdgeSpec]
    coef: np.ndarray            # (sum K_i,) edge coefficients
    intercept: float
    centres: List[np.ndarray]   # column means per edge (training set)
    rank: int
    P: int
    t_lsq: float                # seconds for building the design and solving

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        y = np.full(X.shape[0], self.intercept)
        off = 0
        for i, s in enumerate(self.specs):
            F = E.features(s, X[:, i]) - self.centres[i]
            y = y + F @ self.coef[off:off + s.K]
            off += s.K
        return y


def design(specs: Sequence[E.EdgeSpec], X: np.ndarray, centres=None):
    blocks, cs = [], []
    for i, s in enumerate(specs):
        F = E.features(s, X[:, i])
        c = F.mean(axis=0) if centres is None else centres[i]
        blocks.append(F - c)
        cs.append(c)
    return np.hstack(blocks), cs


def fit(specs: Sequence[E.EdgeSpec], X: np.ndarray, y: np.ndarray,
        rcond: Optional[float] = None) -> Fit:
    """Least squares in float64; rcond=None is numpy's default (machine-precision cutoff)."""
    t0 = time.perf_counter()
    A, cs = design(specs, X)
    ym = float(np.mean(y))
    coef, _, rank, _ = np.linalg.lstsq(A, y - ym, rcond=rcond)
    t1 = time.perf_counter()
    return Fit(list(specs), coef, ym, cs, int(rank), n_params(specs), t1 - t0)


def errors(fitres: Fit, X: np.ndarray, y: np.ndarray) -> dict:
    """Errors on (X, y): absolute RMSE and max error (targets have sup|f| = 1) and relative RMSE."""
    r = fitres.predict(X) - y
    rmse = float(np.sqrt(np.mean(r * r)))
    return {"rmse": rmse, "max": float(np.max(np.abs(r))),
            "rel_rmse": rmse / max(float(np.sqrt(np.mean(y * y))), 1e-300)}


def time_forward(fitres: Fit, X: np.ndarray, repeats: int = 5) -> float:
    """Median wall time (s) of one forward pass on X."""
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fitres.predict(X)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
