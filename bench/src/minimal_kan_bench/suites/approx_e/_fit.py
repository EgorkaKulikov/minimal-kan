"""Least-squares ceiling of one edge: admissibility gate and fits (former ``core.gate``, ``core.lsq_fit``,
``common.lsq_generic``).

* ``gated_basis(params, n)`` -- the minimal-spline basis of the group on the uniform grid of [-1, 1] with n
  intervals, or None with the reasons of rejection.  Gate: construction with the admissibility checks of
  ``minimal_kan.basis.checks`` (Wronskian, degenerate steps; strict), finite values and partition of unity
  max |sum_j omega_j - 1| <= 1e-11 on 40 n equispaced points (former Q1 threshold and density).  A rejected
  basis is excluded, never repaired.
* ``fit_ms`` -- ``minimal_kan.fit.lsq_fit_function`` (gelsd on 4001 points, errors on 20011 points).
* ``fit_design`` -- the same protocol for any design (cubic B-spline reference of equal budget).

Families: B (``Poly``), T (``LocalTrig(gamma)``), H (``LocalHyp(kappa)`` = span{1, sinh kt, cosh kt});
T and H in the stable local frames.
"""
from __future__ import annotations

from ...common.families import generating as generating_fam

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from minimal_kan import basis as MB
from minimal_kan.baselines import BSplineBasis
from minimal_kan.fit import lsq_fit_function

F64 = torch.float64
POU_TOL = 1e-11
DENSE = 40


def generating(params: Dict[str, Any]) -> MB.GeneratingFunction:
    """B | T (gamma) | H (kappa) from method params (common.families)."""
    fam = params["family"]
    if fam not in ("B", "T", "H"):
        raise ValueError(f"approx_e: unknown family {fam!r} (B, T, H)")
    return generating_fam(fam, params)


def gated_basis(params: Dict[str, Any], n: int, a: float = -1.0, b: float = 1.0
                ) -> Tuple[Optional[MB.MinimalSplineBasis], List[str]]:
    try:
        basis = MB.MinimalSplineBasis.uniform(n, a, b, generating(params))
    except (ValueError, FloatingPointError, RuntimeError, ZeroDivisionError) as exc:
        return None, [f"construction: {type(exc).__name__}: {exc}"]
    with torch.no_grad():
        W = basis.dense(torch.linspace(a, b, DENSE * n + 1, dtype=F64)[:-1])
    if not bool(torch.isfinite(W).all()):
        return None, ["non-finite basis values"]
    pou = float((W.sum(-1) - 1.0).abs().max())
    if pou > POU_TOL:
        return None, [f"partition of unity {pou:.3e} > {POU_TOL:g}"]
    return basis, []


def fit_ms(basis: MB.MinimalSplineBasis, f: Callable[[Tensor], Tensor]) -> Dict[str, Any]:
    r = lsq_fit_function(basis, f)
    return {"rmse_test": r.rmse, "linf": r.linf, "cond": r.cond, "gate": True, "n_basis": r.n_basis}


def fit_design(design: Callable[[Tensor], Tensor], f: Callable[[Tensor], Tensor], a: float = -1.0,
               b: float = 1.0, n_fit: int = 4001, n_eval: int = 20011) -> Dict[str, Any]:
    with torch.no_grad():
        t_fit = torch.linspace(a, b, n_fit, dtype=F64)
        A = design(t_fit)
        coef = torch.linalg.lstsq(A, f(t_fit).unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        try:
            cond = float(torch.linalg.cond(A))
        except (RuntimeError, ValueError):  # linalg failure -> cond = inf (diagnostic only)
            cond = float("inf")
        t_ev = torch.linspace(a, b, n_eval, dtype=F64)
        resid = design(t_ev) @ coef - f(t_ev)
        rmse = float(torch.sqrt((resid ** 2).mean()))
        linf = float(resid.abs().max())
    return {"rmse_test": rmse, "linf": linf, "cond": cond, "gate": True, "n_basis": int(A.shape[-1])}


def cubic_reference(n: int, a: float = -1.0, b: float = 1.0) -> BSplineBasis:
    """Cubic B-splines of equal budget: G + 3 = n + 2, i.e. G = n - 1 (former ``common.cubic_basis_for``)."""
    return BSplineBasis(n - 1, 3, a, b, clamp=True)
