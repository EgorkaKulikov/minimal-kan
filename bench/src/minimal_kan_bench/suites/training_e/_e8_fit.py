"""Pieces of E8 on ``minimal_kan.{basis,fit,baselines}`` (no training here; Q2 training is ``_e8_joint``).

* ``gated8(fam, value, n)`` -- minimal-spline basis B / T (``LocalTrig``) / H (``LocalHyp``, p = q) on the uniform
  grid of [-1, 1], or None and the reasons.  Gate: finite values, partition of unity <= 1e-11 on 40 n points and
  the chain denominator >= 1e-12 (``_e4_fit``), and the former Q4 (``_e8_gate``); the construction check of the Wronskian is OFF (``check=False``):
  for H at kappa h >= 1.7 (n = 20) it reports sign changes of a Wronskian that has none (overflow of the numeric
  check on the extended nodes), the former gate accepted these configurations.
* ``split_fit_val`` / ``fit_val_error`` -- former ``common_e810``: fit 600 / validation 600 points ~ U[-1, 1] from
  one generator, test = linspace(-1, 1, 20011); coefficients by gelsd on the fit points.
* ``two_stage`` -- former ``run_e8_shape.two_stage`` (Q1): 40-point logspace scan of the dimensionless shape over
  ``ShapeRange`` plus two refinements (9 points around the best), choice by the VALIDATION error.
* ``ceiling`` -- former ``lsq_ceiling`` = ``minimal_kan.fit.lsq_fit_function`` (4001 fit, ``n_eval`` points).
* ``rival_basis`` -- the rivals of the evaluation-grid check (former ``design_of``): cubic B-splines
  (G = n - 1, clamp), Fourier (sin_cos, n + 2 columns) and Chebyshev (n + 2 columns) on the unit input map.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

from minimal_kan import basis as MB
from minimal_kan.baselines import BSplineBasis, ChebyshevBasis, FourierBasis
from minimal_kan.fit import lsq_fit_function
from minimal_kan.fit.shape import ShapeRange

from ._e4_fit import DEN_TOL, DENSE, POU_TOL, chain_den
from ._e8_gate import REPRO_TOL, repro_err
from ._e8_targets import A, B, F64

RNG = ShapeRange()
EPS_FLOOR = 1e-13


def generating8(fam: str, value: Optional[float]) -> MB.GeneratingFunction:
    if fam == "B":
        return MB.Poly()
    if fam == "T":
        return MB.LocalTrig(float(value))
    if fam == "H":
        return MB.LocalHyp(float(value))
    raise ValueError(f"training_e (E8): unknown family {fam!r}")


def gated8(fam: str, value: Optional[float], n: int) -> Tuple[Optional[MB.MinimalSplineBasis], List[str]]:
    gen = generating8(fam, value)
    try:
        basis = MB.MinimalSplineBasis.uniform(int(n), A, B, gen, check=False)
    except (ValueError, FloatingPointError, RuntimeError, ZeroDivisionError) as exc:
        return None, [f"construction: {type(exc).__name__}: {exc}"]
    with torch.no_grad():
        W = basis.dense(torch.linspace(A, B, DENSE * int(n) + 1, dtype=F64)[:-1])
    if not bool(torch.isfinite(W).all()):
        return None, ["non-finite basis values"]
    pou = float((W.sum(-1) - 1.0).abs().max())
    if pou > POU_TOL:
        return None, [f"partition of unity {pou:.3e} > {POU_TOL:g}"]
    den = chain_den(gen, (B - A) / int(n))
    if den <= DEN_TOL:
        return None, [f"chain denominator at rounding level: {den:.1e}"]
    if fam != "B":
        rep = repro_err(basis, fam, value)
        if not rep <= REPRO_TOL:
            return None, [f"Q4 reproduction of phi {rep:.3e} > {REPRO_TOL:g}"]
    return basis, []


def safe_ratio(num: float, den: float, floor: float = EPS_FLOOR) -> Optional[float]:
    if math.isnan(num) or math.isnan(den) or den < floor:
        return None
    return num / den


def split_fit_val(f, seed: int, n_fit: int = 600, n_val: int = 600, n_test: int = 20011):
    gen = torch.Generator().manual_seed(int(seed))
    u_fit = A + (B - A) * torch.rand(n_fit, generator=gen, dtype=F64)
    u_val = A + (B - A) * torch.rand(n_val, generator=gen, dtype=F64)
    u_te = torch.linspace(A, B, n_test, dtype=F64)
    return u_fit, f(u_fit), u_val, f(u_val), u_te, f(u_te)


def fit_val_error(design, u_fit, y_fit, u_val, y_val, u_te, y_te) -> Tuple[float, float]:
    with torch.no_grad():
        c = torch.linalg.lstsq(design(u_fit), y_fit.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        e_val = float(torch.sqrt((((design(u_val) @ c) - y_val) ** 2).mean()))
        e_te = float(torch.sqrt((((design(u_te) @ c) - y_te) ** 2).mean()))
    return e_val, e_te


def two_stage(f, fam: str, n: int, seed: int, n_scan: int = 40, refine: int = 2) -> Dict[str, object]:
    h = (B - A) / n
    data = split_fit_val(f, seed)
    scan, rejected = [], []

    def probe(vals):
        for v in vals:
            if not (RNG.lo <= v <= RNG.hi):
                continue
            basis, why = gated8(fam, v / h, n)
            if basis is None:
                rejected.append((v, why))
                continue
            e_val, e_te = fit_val_error(basis.dense, *data)
            scan.append((v, e_val, e_te))

    probe(torch.logspace(math.log10(RNG.lo), math.log10(RNG.hi), n_scan, dtype=F64).tolist())
    for _ in range(refine):
        scan.sort(key=lambda p: p[1])
        v0 = scan[0][0]
        span = max(0.25 * v0, 1e-3)
        probe(torch.linspace(max(RNG.lo, v0 - span), min(RNG.hi, v0 + span), 9, dtype=F64).tolist())
    scan.sort(key=lambda p: p[1])
    v_best, e_val, e_te = scan[0]
    return {"value": v_best, "physical": v_best / h, "e_val": e_val, "e_test": e_te, "n_evals": len(scan),
            "n_rejected": len(rejected), "rejected": [[v, "; ".join(w)] for v, w in rejected]}


def ceiling(basis, f, n_eval: int = 20011) -> float:
    return lsq_fit_function(basis, f, n_eval=n_eval).rmse


class _Rival:
    """Adapter of an EdgeBasis to the ``lsq_fit_function`` interface (a, b, n, n_basis, dense, gen.family)."""

    def __init__(self, label: str, bas, n: int):
        self.label, self.bas, self.n = label, bas, int(n)
        self.a, self.b, self.n_basis = A, B, bas.n_basis
        self.gen = type("G", (), {"family": label, "extra_repr": lambda _s: label})()

    def dense(self, t):
        return self.bas(t)


def rival_basis(label: str, n: int):
    nb = int(n) + 2
    if label == "cubic":
        bas = BSplineBasis(grid_size=int(n) - 1, order=3, a=A, b=B, clamp=True, dtype=F64)
    elif label == "fourier":
        bas = FourierBasis(nb // 2, A, B, constant=(nb % 2 == 1), order="sin_cos", input_map="unit", clamp=True,
                           dtype=F64)
    elif label == "chebyshev":
        bas = ChebyshevBasis(nb - 1, A, B, input_map="unit", clamp=True, dtype=F64)
    else:
        raise ValueError(f"training_e (E8): unknown rival {label!r}")
    return _Rival(label, bas, n)
