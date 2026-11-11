"""Pieces of E4 on ``minimal_kan.{basis,nn,fit}`` and ``minimal_kan_bench.training``.

* ``generating(fam, value)`` -- B = ``Poly``, T = ``LocalTrig(gamma)``, H = ``LocalHyp(kappa)`` (p = q = kappa),
  stable local frames.
* ``gated(fam, value, n)`` -- basis on the uniform grid of [-1, 1] with n intervals, or None and the reasons.
  Gate (former ``core.gate`` Q1 and Q7): construction with the admissibility checks of
  ``minimal_kan.basis.checks`` (Wronskian, degenerate steps), finite values and partition of unity <= 1e-11 on
  40 n points, and the chain denominator |d.phi'| / (|d| |phi'|) >= 1e-12 (family T at gamma h = pi m, where the
  computed basis is arbitrary although a partition of unity).  A rejected basis is excluded, never repaired.
* ``e0`` -- ``minimal_kan.fit.lsq_fit_function`` (gelsd on 4001 points, RMSE on 20011 points).
* ``dataset`` -- former ``core.training.make_dataset``: x ~ U[0, 1] (train then test draw from ``data_seed``),
  inputs 2x - 1.
* ``train_final`` -- KAN [1, 1], coefficients N(0, 0.1^2) (former default), full-batch Adam for ``steps`` epochs,
  TEST RMSE of the FINAL state (former ``train_model`` / ``_train_no_reinit``): ``training.train`` with one
  check at the last step, so the reported state is the final one.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from minimal_kan import basis as MB
from minimal_kan import nn as N
from minimal_kan.fit import lsq_fit_function

from ...training import train

F64 = torch.float64
POU_TOL = 1e-11
DEN_TOL = 1e-12
DENSE = 40
EPS_FLOOR = 1e-13


def generating(fam: str, value: Optional[float]) -> MB.GeneratingFunction:
    if fam == "B":
        return MB.Poly()
    if fam == "T":
        return MB.LocalTrig(float(value))
    if fam == "H":
        return MB.LocalHyp(float(value))
    raise ValueError(f"training_e: unknown family {fam!r} (B, T, H)")


def chain_den(gen: MB.GeneratingFunction, h: float) -> float:
    """min |d.phi'| / (|d| |phi'|) of the chain on a uniform grid (former ``alpha_den_rel_min``)."""
    with torch.no_grad():
        u = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=F64) * h
        P, Q = gen.phi(u, 0), gen.phi(u, 1)
        D = torch.cross(P, Q, dim=-1)[1:4]
        Qm = Q[0:3]
        return float(((D * Qm).sum(-1).abs() / (D.norm(dim=-1) * Qm.norm(dim=-1)).clamp_min(1e-300)).min())


def gated(fam: str, value: Optional[float], n: int) -> Tuple[Optional[MB.MinimalSplineBasis], List[str]]:
    gen = generating(fam, value)
    try:
        basis = MB.MinimalSplineBasis.uniform(n, -1.0, 1.0, gen)
    except (ValueError, FloatingPointError, RuntimeError, ZeroDivisionError) as exc:
        return None, [f"construction: {type(exc).__name__}: {exc}"]
    with torch.no_grad():
        W = basis.dense(torch.linspace(-1.0, 1.0, DENSE * n + 1, dtype=F64)[:-1])
    if not bool(torch.isfinite(W).all()):
        return None, ["non-finite basis values"]
    pou = float((W.sum(-1) - 1.0).abs().max())
    if pou > POU_TOL:
        return None, [f"partition of unity {pou:.3e} > {POU_TOL:g}"]
    den = chain_den(gen, 2.0 / n)
    if den <= DEN_TOL:
        return None, [f"chain denominator d.phi' at rounding level: {den:.1e} <= {DEN_TOL:g}"]
    return basis, []


def e0(basis: MB.MinimalSplineBasis, f) -> float:
    return lsq_fit_function(basis, f).rmse


def dataset(target, data_seed: int, n_train: int, n_test: int) -> Dict[str, Tensor]:
    g = torch.Generator().manual_seed(int(data_seed))
    x_tr = torch.rand(n_train, 1, generator=g, dtype=F64)
    x_te = torch.rand(n_test, 1, generator=g, dtype=F64)
    return {"x_tr": 2.0 * x_tr - 1.0, "y_tr": target(x_tr), "x_te": 2.0 * x_te - 1.0, "y_te": target(x_te)}


def make_model(fam: str, value: Optional[float], n: int, scheme: str = "coef") -> N.KAN:
    spec = N.EdgeSpec(generating(fam, value), n=int(n), a=-1.0, b=1.0, check=False)
    return N.KAN([1, 1], spec, base=None, init=N.InitConfig(scheme, 0.1))


def train_final(model, data: Dict[str, Tensor], seed: Optional[int], steps: int, lr: float) -> float:
    """seed None: the model is already initialised (former ``_train_no_reinit``)."""
    r = train(model, data, seed=seed, init="generator" if seed is not None else "none", optimizer="adam",
              lr=lr, steps=int(steps), check_every=int(steps))
    return float(r["rmse_test"])


def median3(xs: List[float]) -> float:
    return sorted(xs)[len(xs) // 2]
