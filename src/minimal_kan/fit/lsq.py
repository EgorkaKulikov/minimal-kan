"""Direct least squares on the minimal-spline basis: edge fits, sweeps, linear ODE collocation.

Two entry points for one edge:

* ``lsq_fit_function(basis, f)`` -- min_c ||f - sum_j c_j omega_j||_2 for a known function f:
  torch ``lstsq`` with the SVD driver
  ``gelsd`` on a grid of at least ``n_fit`` points, error on a separate grid of at least ``n_eval`` points,
  returns ``LsqResult``.
* ``fit_edge(basis_like, t, y)`` -- weighted least squares on given data:
  numpy ``lstsq`` (gelsd), rcond = 1e-13.

``solve_linear_ode`` is the least-squares collocation solver for a_2 u'' + a_1 u' + a_0 u = f.
``basis_like`` is any object with
``n_basis`` and ``eval(t, deriv) -> (..., n_basis)`` (``MinimalSplineBasis``, ``Reflected``).
The coefficients are linear in the data, so these solvers apply to one edge or to a one-layer
additive model with a block design matrix; a trainable shape parameter enters the basis
nonlinearly and is handled by ``minimal_kan.fit.shape``.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

__all__ = ["LsqResult", "lsq_fit_function", "lsq_sweep", "describe_basis",
           "fit_edge", "solve_linear_ode", "evaluate", "design", "Reflected",
           "rel_l2", "rel_linf", "deriv_error"]

_DT = torch.float64
_RCOND = 1e-13
_TAU = 1e-8   # collocation row degeneracy threshold (fraction of the largest row norm)


# ----------------------------------------------------------------------------------------------
#  Fit of a known function (one edge)
# ----------------------------------------------------------------------------------------------

@dataclass
class LsqResult:
    """Result of the direct least-squares fit of one edge.

    config  -- one-line description of the basis;  family -- generating family code;
    n       -- number of grid intervals;           n_basis -- n + 2;
    rmse    -- RMS error on the independent evaluation grid (quadrature-weighted if supplemented);
    linf    -- max error on that grid;
    cond    -- condition number of the design matrix used in the fit;  coef -- coefficients (n_basis,);
    gate_ok -- False if the admissibility check rejected the basis (rmse, linf, cond are nan);
    cond_error -- None, or the reason why cond could not be computed or the design is rank deficient
                  (cond is then inf; rank deficiency also gives nan errors).
    """

    config: str
    family: str
    n: int
    n_basis: int
    rmse: float
    linf: float
    cond: float
    coef: Tensor
    gate_ok: bool
    cond_error: Optional[str] = None

    def __str__(self) -> str:
        return (f"lsq: {self.config}  n_basis={self.n_basis:3d}  "
                f"rmse={self.rmse:.4e}  linf={self.linf:.4e}  cond={self.cond:.2e}"
                + ("" if self.gate_ok else "   (GATE REJECT)"))


def describe_basis(basis) -> str:
    """One-line description: family and shape parameters, number of intervals, interval."""
    return f"{basis.gen.extra_repr()}, n={basis.n}, [{basis.a:g},{basis.b:g}]"


def _sampling_points(basis, count: int, fractions: tuple) -> tuple[Tensor, Optional[Tensor]]:
    t = torch.linspace(basis.a, basis.b, count, dtype=_DT)
    x = getattr(basis, "x", None)
    if x is None:
        return t, None
    h = x.diff()
    if torch.allclose(h, h[:1], rtol=1e-12, atol=0):
        return t, None
    # Keep the equispaced grid but resolve the local space on undersampled cells.
    start = torch.searchsorted(t, x[:-1], right=True)
    end = torch.searchsorted(t, x[1:])
    sparse = end - start < len(fractions)
    if not sparse.any():
        return t, None
    extra = x[:-1][sparse, None] + h[sparse, None] * t.new_tensor(fractions)
    # Knots separate cells so extra points in narrow cells do not change their mass.
    t = torch.cat((t, x, extra.flatten())).unique(sorted=True)
    gaps = t.diff() / (t[-1] - t[0])
    weights = torch.cat((gaps[:1], gaps[:-1] + gaps[1:], gaps[-1:])) * 0.5
    return t, weights


def lsq_fit_function(basis, f: Callable[[Tensor], Tensor], n_fit: int = 4001,
                     n_eval: int = 20011,
                     admissible: Optional[Callable[[object], bool]] = None) -> LsqResult:
    """Direct solution of min_c ||f - sum_j c_j omega_j||_2 on [a, b] of ``basis``.

    f          -- function of one variable, (T,) -> (T,) on points of [a, b];
    n_fit      -- number of equispaced points of the least-squares problem;
    n_eval     -- number of equispaced points of a separate evaluation grid;
                  on nonuniform meshes the grids add different interior samples to cells
                  containing fewer than three samples. Supplemented grids include the knots
                  and use trapezoidal weights for the fit and RMS error, respectively.
    admissible -- optional check basis -> bool (e.g. a gate). A rejected basis gives a result
                  with gate_ok=False and nan errors: exclude it from comparisons, do not repair it.
    """
    if admissible is not None and not admissible(basis):
        nan = float("nan")
        return LsqResult(describe_basis(basis), basis.gen.family, basis.n, basis.n_basis,
                         nan, nan, nan, torch.zeros(basis.n_basis, dtype=_DT), False)
    with torch.no_grad():
        t_fit, w_fit = _sampling_points(basis, n_fit, (0.25, 0.5, 0.75))
        A = basis.dense(t_fit)
        y = f(t_fit)
        if w_fit is not None:
            scale = w_fit.sqrt()
            A, y = A * scale[:, None], y * scale
        fit = torch.linalg.lstsq(A, y.unsqueeze(-1), driver="gelsd")
        coef = fit.solution.squeeze(-1)
        rank = int(fit.rank)
        if rank < basis.n_basis:
            cond_error = f"rank-deficient design ({rank} < {basis.n_basis})"
            warnings.warn(f"lsq_fit_function: {cond_error}", RuntimeWarning, stacklevel=2)
            return LsqResult(describe_basis(basis), basis.gen.family, basis.n, basis.n_basis,
                             float("nan"), float("nan"), float("inf"), coef, True, cond_error)
        cond_error = None
        try:
            cond = float(torch.linalg.cond(A))
        except (RuntimeError, ValueError) as exc:      # LinAlgError (SVD did not converge) and bad input
            cond, cond_error = float("inf"), f"{type(exc).__name__}: {exc}"
            warnings.warn(f"lsq_fit_function: cond(A) not computed ({cond_error}); cond = inf",
                          RuntimeWarning, stacklevel=2)
        t_ev, w_ev = _sampling_points(basis, n_eval, (0.125, 0.375, 0.875))
        resid = basis.dense(t_ev) @ coef - f(t_ev)
        sq = resid ** 2
        rmse = float(torch.sqrt(sq.mean() if w_ev is None else torch.dot(w_ev, sq)))
        linf = float(resid.abs().max())
    return LsqResult(describe_basis(basis), basis.gen.family, basis.n, basis.n_basis,
                     rmse, linf, cond, coef, True, cond_error)


def lsq_sweep(bases: Sequence, f: Callable[[Tensor], Tensor], **kw) -> List[LsqResult]:
    """``lsq_fit_function`` for every basis of the list, all treated identically."""
    return [lsq_fit_function(b, f, **kw) for b in bases]


# ----------------------------------------------------------------------------------------------
#  Weighted fit on data, linear ODE collocation (numpy lstsq, gelsd, rcond = 1e-13)
# ----------------------------------------------------------------------------------------------

def _np(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def design(basis_like, t, deriv: int = 0) -> np.ndarray:
    """Design matrix B^{(deriv)}(t_i)_k, shape (M, n_basis)."""
    tt = torch.as_tensor(_np(t).reshape(-1), dtype=_DT)
    with torch.no_grad():
        return _np(basis_like.eval(tt, deriv))


def evaluate(basis_like, coeffs, t, deriv: int = 0) -> np.ndarray:
    return design(basis_like, t, deriv) @ _np(coeffs)


class Reflected:
    """Reflected basis b_k(a+b-t); the derivative of order d gets the factor (-1)^d.

    ``base`` must be built on the reflected nodes a+b-x (the same nodes for a uniform grid).
    Turns TE_lambda (1, t, e^{-lambda t}) into span{1, t, e^{-lambda(b-t)}} (layer at the right end).
    """

    def __init__(self, base, a: float, b: float):
        self.base, self.a, self.b = base, float(a), float(b)

    @property
    def n_basis(self) -> int:
        return self.base.n_basis

    def eval(self, t, deriv: int = 0):
        t = torch.as_tensor(t, dtype=_DT)
        return self.base.eval(self.a + self.b - t, deriv) * (-1.0) ** deriv


def fit_edge(basis_like, t, y, weights=None, rcond: float = _RCOND):
    """min ||W^{1/2}(A c - y)||_2, A = B(t). Returns (c, residual norm)."""
    A = design(basis_like, t, 0)
    yv = _np(y).reshape(-1)
    if yv.size != A.shape[0]:
        raise ValueError("fit_edge requires one target per sample")
    if weights is not None:
        s = np.sqrt(_np(weights).reshape(-1))
        A, yv = A * s[:, None], yv * s
    c, *_ = np.linalg.lstsq(A, yv, rcond=rcond)
    return torch.from_numpy(c), float(np.linalg.norm(A @ c - yv))


def solve_linear_ode(basis_like, coeffs_fn, f_fn, colloc, bc_rows,
                     w_bc: float = 10.0, rcond: float = _RCOND, tau: float = _TAU):
    """L u = a_2 u'' + a_1 u' + a_0 u = f by least-squares collocation.

    coeffs_fn(t) -> (a_0, a_1, a_2) (tensors or scalars); f_fn(t) -> f;
    bc_rows: list of (t0, derivative order, value).
    Every row (with its right-hand side) is divided by its l2 norm, then the boundary rows are
    multiplied by w_bc (the weight is applied after normalisation, otherwise normalisation would
    cancel it). A collocation row is divided by max(||row||, tau*R), R the largest collocation row
    norm before scaling: rows with norm < tau*R ("degenerate": the operator nearly annihilates the
    basis at the point) are not inflated to unit norm, otherwise rounding noise gives coefficients
    up to 1e160 at moderate cond. Boundary rows are divided by their own norm.
    Returns cond (kappa_2 of the final matrix), cond_raw (before scaling), cond_rownorm (plain l2
    row normalisation), n_degen (number of degenerate rows), coef_max = max|c|.
    """
    t = torch.as_tensor(_np(colloc).reshape(-1), dtype=_DT)
    M = t.numel()
    a = [np.broadcast_to(_np(v), (M,)) for v in coeffs_fn(t)]
    A = sum(a[k][:, None] * design(basis_like, t, k) for k in range(3))
    rhs = np.broadcast_to(_np(f_fn(t)), (M,)).astype(np.float64)
    Ab = np.asarray([design(basis_like, [t0], int(k))[0] for t0, k, _ in bc_rows],
                    dtype=np.float64).reshape(-1, basis_like.n_basis)
    rb = np.array([float(v) for _, _, v in bc_rows])
    Mat = np.vstack([A, Ab])
    r = np.concatenate([rhs, rb])
    if not Mat.shape[0]:
        raise ValueError("solve_linear_ode requires collocation or boundary rows")
    nrm = _row_norms(Mat)
    m_max = float(nrm[:M].max()) if M else 0.0
    floor = float(tau) * m_max
    n_degen = int(np.count_nonzero(nrm[:M] < floor))
    nrm_old = nrm.copy()
    nrm_old[nrm_old == 0.0] = 1.0
    nrm[:M] = np.maximum(nrm[:M], floor)      # collocation rows only
    nrm[nrm == 0.0] = 1.0
    wts = np.concatenate([np.ones(M), np.full(len(bc_rows), float(w_bc))])
    cond_raw = _cond(Mat)
    cond_rownorm = _cond(_scale_rows(Mat, wts, nrm_old))
    Mat = _scale_rows(Mat, wts, nrm)
    r = r * wts / nrm
    c, _, rank, sv = np.linalg.lstsq(Mat, r, rcond=rcond)
    return {"coeffs": torch.from_numpy(c),
            "cond": float(sv[0]) / float(sv[-1]) if sv[-1] > 0 else float("inf"),
            "residual": float(np.linalg.norm(Mat @ c - r)), "rank": int(rank),
            "n_degen": n_degen, "row_norm_max": m_max, "tau": float(tau),
            "cond_raw": cond_raw, "cond_rownorm": cond_rownorm,
            "coef_max": float(np.max(np.abs(c))) if c.size else 0.0}


def _row_norms(mat: np.ndarray) -> np.ndarray:
    """Keep ordinary row norms bitwise; avoid squaring extreme magnitudes."""
    with np.errstate(over="ignore", under="ignore"):
        norms = np.linalg.norm(mat, axis=1)
    # A subnormal sum of squares loses precision even before it rounds to zero.
    extreme = (norms < math.sqrt(np.finfo(np.float64).tiny)) | ~np.isfinite(norms)
    if extreme.any():
        norms[extreme] = np.hypot.reduce(mat[extreme], axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("collocation and boundary row norms must be finite")
    return norms


def _scale_rows(mat: np.ndarray, weights: np.ndarray, norms: np.ndarray) -> np.ndarray:
    # Keep multiplication by the reciprocal for ordinary rows (stored results).
    # For subnormal norms the reciprocal itself may overflow, even though the
    # normalized row is representable; divide the row directly in that case.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        factors = weights / norms
        scaled = mat * factors[:, None]
    extreme = ~np.isfinite(factors) | ((factors == 0) & (weights != 0))
    if extreme.any():
        scaled[extreme] = (mat[extreme] / norms[extreme, None]) * weights[extreme, None]
    return scaled


def _cond(mat) -> float:
    """kappa_2 = s_max/s_min (inf if s_min = 0 or the matrix has non-finite entries)."""
    if not np.isfinite(mat).all():
        return float("inf")
    s = np.linalg.svd(mat, compute_uv=False)
    return float(s[0]) / float(s[-1]) if s[-1] > 0 else float("inf")


def _error_vectors(u_h, u):
    a, b = _np(u_h).reshape(-1), _np(u).reshape(-1)
    if a.size != b.size or not a.size:
        raise ValueError("relative error requires equal nonempty sample counts")
    return a, b


def rel_l2(u_h, u):
    """(||u_h-u||_2/||u||_2, False); if ||u||_2 < 1e-12 sqrt(M): (RMS, True)."""
    a, b = _error_vectors(u_h, u)
    d = a - b
    den = float(np.linalg.norm(b))
    if den < 1e-12 * math.sqrt(d.size):
        return float(np.linalg.norm(d) / math.sqrt(d.size)), True
    return float(np.linalg.norm(d) / den), False


def rel_linf(u_h, u):
    """(max|u_h-u|/max|u|, False); if max|u| < 1e-12: (max|u_h-u|, True)."""
    a, b = _error_vectors(u_h, u)
    d = np.abs(a - b)
    den = float(np.max(np.abs(b)))
    if den < 1e-12:
        return float(d.max()), True
    return float(d.max() / den), False


def deriv_error(basis_like, coeffs, t, du_exact, k: int = 1):
    """Relative L2 error of the derivative of order k (rel_l2 rule)."""
    return rel_l2(evaluate(basis_like, coeffs, t, k), du_exact)
