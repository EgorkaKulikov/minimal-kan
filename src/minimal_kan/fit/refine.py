"""Exact refinement of a minimal-spline edge to a nested grid.

On [a, b] the basis of ``MinimalSplineBasis(nodes, gen)`` spans the space of C^(m-1) functions that are
piecewise in span(phi) on the intervals of ``nodes`` (dimension n + m). If the new nodes contain
the old ones and the generating space is the same, the old space is a subspace of the new one
(calibration relations of Dem'yanovich: Mat. Model. 18(10), 2006, Thm. 4), so every edge
g = sum_j c_j omega_j has an exact representation on the new grid. ``refine`` finds it by least
squares on points of every new interval and checks the residual; a non-nested grid is rejected
before any computation, and a residual above the tolerance raises (it means the spaces are not
nested, e.g. a shape parameter moved between building the two bases).
"""
from __future__ import annotations

from typing import Tuple, Union

import torch
from torch import Tensor

from minimal_kan.basis import MinimalSplineBasis
from minimal_kan.basis.grid import uniform

__all__ = ["refine", "refined_basis", "is_nested", "refine_residual", "REFINE_TOL"]

_DT = torch.float64
REFINE_TOL = 1e-10      # max |g_new - g_old| / max(1, max |g_old|) on the sample points
_NODE_TOL = 1e-12       # relative to b - a, for "old node is a new node"
_PTS_PER_INTERVAL = 6


def _sample(x: Tensor, order: int = 2) -> Tensor:
    count = max(_PTS_PER_INTERVAL, order + 1)
    s = (torch.arange(count, dtype=_DT) + 0.5) / count
    return torch.cat([(x[:-1, None] + (x[1:] - x[:-1])[:, None] * s[None, :]).reshape(-1), x])


@torch.no_grad()
def refine_residual(old: MinimalSplineBasis, coef: Tensor, new: MinimalSplineBasis,
                    coef_new: Tensor) -> float:
    """max |g_new - g_old| on the sample points of ``refine`` (points of every interval of ``new``)."""
    t = _sample(new.x, new.order)
    a = old.dense(t) @ coef.reshape(-1, old.n_basis).T
    b = new.dense(t) @ coef_new.reshape(-1, new.n_basis).T
    return float((a - b).abs().max())


def _as_nodes(basis: MinimalSplineBasis, new_grid: Union[int, Tensor]) -> Tensor:
    if isinstance(new_grid, int):
        return uniform(int(new_grid), basis.a, basis.b)
    return torch.as_tensor(new_grid, dtype=_DT)


def is_nested(old: Tensor, new: Tensor) -> bool:
    """True if ``new`` has the same end points as ``old`` and contains every node of ``old``."""
    if old.ndim != 1 or new.ndim != 1 or old.numel() < 2 or new.numel() < old.numel():
        return False
    steps = old.diff()
    if not bool(torch.isfinite(old).all() and torch.isfinite(new).all()
                and (steps > 0).all() and (new.diff() > 0).all()):
        return False
    span = float(old[-1] - old[0])
    # Relative to the actual span, not an absolute unit-length floor. Limit
    # each tolerance by the neighboring old steps so the matching windows
    # are disjoint, even for strongly clustered grids.
    local = torch.cat([steps[:1], torch.minimum(steps[:-1], steps[1:]), steps[-1:]])
    tol = (0.25 * local).clamp_max(_NODE_TOL * span)
    if abs(new[0] - old[0]) > tol[0] or abs(new[-1] - old[-1]) > tol[-1]:
        return False
    d = (old[:, None] - new[None, :]).abs().min(dim=1).values
    return bool((d <= tol).all())


def _check_nested(basis: MinimalSplineBasis, new: Tensor) -> None:
    if not is_nested(basis.x, new):
        raise ValueError("the new grid is not nested: it must have the same end points and "
                         "contain every node of the old grid")


def refined_basis(basis: MinimalSplineBasis, new_grid: Union[int, Tensor]) -> MinimalSplineBasis:
    """Basis with the same generating space on the nested grid ``new_grid`` (nodes or uniform n)."""
    new = _as_nodes(basis, new_grid)
    _check_nested(basis, new)
    return MinimalSplineBasis(new, basis.gen)


def _checked_coefficients(basis: MinimalSplineBasis, coef: Tensor) -> Tensor:
    coef = torch.as_tensor(coef, dtype=_DT)
    if coef.shape[-1] != basis.n_basis:
        raise ValueError(f"coef has {coef.shape[-1]} columns, the basis has {basis.n_basis}")
    return coef


@torch.no_grad()
def _refine_to_basis(basis: MinimalSplineBasis, coef: Tensor, target: MinimalSplineBasis) -> Tensor:
    """Refine onto an existing nested basis built with the same generating object."""
    coef = _checked_coefficients(basis, coef)
    _check_nested(basis, target.x)
    if target.gen is not basis.gen:
        raise ValueError("the target basis must use the same generating object")
    return _solve_refinement(basis, coef, target)


@torch.no_grad()
def refine(basis: MinimalSplineBasis, coef: Tensor, new_grid: Union[int, Tensor],
           return_basis: bool = False) -> Union[Tensor, Tuple[Tensor, MinimalSplineBasis]]:
    """Coefficients of the same edge(s) on the nested grid ``new_grid``.

    coef     -- (..., n_basis) coefficients on ``basis`` (any leading batch shape);
    new_grid -- nodes of the new grid (float64, strictly increasing) or the number of intervals
                of a uniform grid on [a, b];
    returns  -- coef_new (..., n_new + m); with return_basis=True also the new basis.
    Raises ValueError for a non-nested grid or a residual above ``REFINE_TOL``.
    """
    coef = _checked_coefficients(basis, coef)
    nb = refined_basis(basis, new_grid)
    out = _solve_refinement(basis, coef, nb)
    return (out, nb) if return_basis else out


def _solve_refinement(basis: MinimalSplineBasis, coef: Tensor, nb: MinimalSplineBasis) -> Tensor:
    t = _sample(nb.x, nb.order)
    flat = coef.reshape(-1, basis.n_basis)                      # (B, n_old + m)
    old_vals = basis.dense(t) @ flat.T                          # (m, B)
    W = nb.dense(t)                                             # (m, n_new + m)
    sol = torch.linalg.lstsq(W, old_vals, driver="gelsd").solution
    resid = float((W @ sol - old_vals).abs().max())
    scale = max(1.0, float(old_vals.abs().max()))
    if resid > REFINE_TOL * scale:
        raise ValueError(f"refinement is not exact (residual {resid:.2e}): the generating space "
                         "or the grid is not nested")
    return sol.T.reshape(*coef.shape[:-1], nb.n_basis)
