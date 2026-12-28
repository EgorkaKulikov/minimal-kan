"""QI operators c = Lambda v for minimal splines.

For m != 2, theta uses m subdivisions per cell and local minimum-norm weights.
The following stencil details describe the quadratic case.
Lambda in R^{N x M} (torch float64, dense; intended for N = n+2 <= 500), points tau (M).
c_j (column j+2 of MinimalSplineBasis) = sum_m Lambda[j+2, m] v_m, v_m = f(tau_m).
  'theta'      -- projection type: local biorthogonalisation M_j w = e_j (rows = indices i,
                  columns = points) on nodes and midpoints, M = 2n+1 (x_m -> 2m, xb_m -> 2m+1).
                  Interior j = 0..n-3: points (x_j, xb_j, xb_{j+1}, xb_{j+2}, x_{j+3}),
                  rows i = j-2..j+2. Edge j (-2, -1, n-2, n-1): the minimal subset of
                  nodes/midpoints in supp omega_j cap [a,b] giving a square invertible system
                  with the rows i nonzero at these points; ties -> min sum|w|.
                  The closed formula (E^2,-DE,CD-BE,-DE,E^2)/K_1 is NOT used.
  'schoenberg' -- tau_j = xb_{j+1} for interior j (0..n-3), midpoint of supp omega_j cap [a,b]
                  for j = -2, -1, n-2, n-1; Lambda = I (M = N).
  'interp'     -- same tau except on a two-interval grid (endpoints and the two midpoints),
                  Lambda = A^{-1}, A = (omega_j(tau_m)) (dense, nonlocal).
  'nodes'      -- tau = x_0..x_n (M = n+1), Lambda = A^+ (rank <= n+1 < N; experiment only).
Lambda is built once from the current shape parameters; build a new operator after a shape step
(``minimal_kan.nn.KANLayer`` does this automatically in 'nodal' parametrisation).
``differentiable_matrix()`` recomputes Lambda from the current basis inside the autograd graph (same
points and local templates), so that c = Lambda v is differentiable in a trainable shape parameter.
Control (validation F2): 'interp'/'nodes' solve through the SVD with cond(A) <= 1e12;
after the build ||Lambda A - I||_inf <= 1e-10 ('theta', 'interp'; A Lambda - I for 'nodes').
Violation: ValueError with the numbers (strict=True, default) or RuntimeWarning and
ok=False (strict=False); numbers in .diagnostics (cond_A, defect, lam_norm).
"""
from __future__ import annotations

import math
import warnings
from itertools import combinations
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from minimal_kan.basis import MinimalSplineBasis

__all__ = ["QIOperator", "make_qi", "KINDS", "qi_fit"]

_DT = torch.float64
KINDS = ("theta", "schoenberg", "interp", "nodes")
_ZERO = 1e-14     # |omega_i(tau)| <= _ZERO counts as zero (support ends give exact zeros)
_COND = 1e12
_DEFECT = 1e-10   # ||Lambda A - I||_inf (A Lambda - I for 'nodes')


class QIOperator:
    """points(), matrix(), apply(values), stencil(), stencil_width(); templates[j] = (S, R)."""

    def __init__(self, kind: str, basis: MinimalSplineBasis, strict: bool = True):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind, self.basis, self.N = kind, basis, basis.n_basis
        self.strict, self.ok, self.diagnostics = bool(strict), True, {}
        self.templates: Dict[int, Tuple[List[int], List[int]]] = {}
        with torch.no_grad():
            self._tau, self._lam = self._build()
            self._check()

    def _A(self, tau: Tensor) -> Tensor:
        return self.basis.eval(tau).detach()        # (M, N): A[m, j+order] = omega_j(tau_m)

    def _build(self) -> Tuple[Tensor, Tensor]:
        x, n = self.basis.x, self.basis.n
        m = self.basis.order
        if m != 2 and self.kind == "theta":
            # Use all cells of the clipped support. Each cell has m+1
            # samples, so the restriction determines every active coefficient.
            u = torch.linspace(0, 1, m + 1, dtype=_DT)[:-1]
            tau = torch.cat(((x[:-1, None] + x.diff()[:, None] * u).flatten(), x[-1:]))
            A = self._A(tau)
            lam = x.new_zeros(self.N, tau.numel())
            for j in range(-m, n):
                lo, hi = max(0, j), min(n, j + m + 1)
                # If clipping makes a boundary stencil ill-conditioned,
                # add adjacent cells up to the original support width.
                while True:
                    S = list(range(m * lo, m * hi + 1))
                    R = list(range(lo - m, hi))
                    w = self._weights(A, S, R, j)
                    error = self._system(A, S, R) @ w
                    error[R.index(j)] -= 1
                    if error.abs().sum() < _DEFECT / 4 or hi - lo >= min(n, m + 1):
                        break
                    if lo == 0:
                        hi += 1
                    else:
                        lo -= 1
                self.templates[j] = S, R
                lam[j + m, S] = w
            return tau, lam
        if self.kind == "theta":
            return self._build_theta()
        if self.kind == "nodes":
            tau = x.clone()
        elif m != 2:
            padded = torch.cat((x[:1].expand(m - 1), x, x[-1:].expand(m - 1)))
            tau = padded.unfold(0, m, 1).mean(-1)
            tau[0], tau[-1] = x[0], x[-1]
        elif self.kind == "interp" and n == 2:
            # The clipped supports for j=-1 and j=0 coincide on a two-interval grid.
            tau = torch.cat((x[:1], x[:-1] + 0.5 * x.diff(), x[-1:]))
        else:   # interior j: xb_{j+1} (Greville); edge j: midpoint of supp cap [a,b]
            j = torch.arange(-2, n)
            tau = 0.5 * (x[j.clamp(0, n)] + x[(j + 3).clamp(0, n)])
            inner = (j >= 0) & (j <= n - 3)
            tau[inner] = 0.5 * (x[j[inner] + 1] + x[j[inner] + 2])
        A = self._A(tau)
        if self.kind == "schoenberg":
            return tau, torch.eye(self.N, dtype=_DT)
        return tau, self._solve(A)       # 'interp': A^{-1}; 'nodes': A^+

    def _build_theta(self) -> Tuple[Tensor, Tensor]:
        x, n = self.basis.x, self.basis.n
        xb = 0.5 * (x[:-1] + x[1:])
        tau = torch.cat([torch.stack([x[:-1], xb], 1).reshape(-1), x[-1:]])
        A = self._A(tau)
        lam = torch.zeros(self.N, tau.numel(), dtype=_DT)
        for j in range(-2, n):
            if 0 <= j <= n - 3:
                S = [2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 5, 2 * j + 6]
                R = list(range(j - 2, j + 3))
                w = self._weights(A, S, R, j)
            else:
                S, R, w = self._edge(A, j, n)
            lam[j + 2, S] = w
            self.templates[j] = (S, R)
        return tau, lam

    def _system(self, A: Tensor, S: List[int], R: List[int]) -> Tensor:
        return A[S][:, [i + self.basis.order for i in R]].T           # M_j: rows i in R, columns points S

    def _weights(self, A, S, R, j) -> Tensor:
        e = torch.zeros(len(R), dtype=_DT)
        e[R.index(j)] = 1.0
        system = self._system(A, S, R)
        if self.basis.order == 2:
            return torch.linalg.solve(system, e)
        # Outer columns can be tiny near the domain boundary. Equilibrate
        # the equations before computing the minimum-norm local dual.
        scale = system.abs().amax(dim=1).clamp_min(torch.finfo(_DT).tiny)
        return torch.linalg.pinv(system / scale[:, None]) @ (e / scale)

    def _edge(self, A, j, n):
        cand = list(range(2 * max(j, 0), 2 * min(j + 3, n) + 1))
        for m in range(1, len(cand) + 1):
            best = None
            for S in combinations(cand, m):
                S = list(S)
                R = [c - 2 for c in range(self.N) if bool((A[S, c].abs() > _ZERO).any())]
                if len(R) != m or j not in R:
                    continue
                if float(torch.linalg.cond(self._system(A, S, R))) > _COND:
                    continue
                w = self._weights(A, S, R, j)
                l1 = float(w.abs().sum())
                if best is None or l1 < best[3]:
                    best = (S, R, w, l1)
            if best is not None:
                return best[0], best[1], best[2]
        raise RuntimeError(f"theta: no invertible local system for j={j}")

    # -- conditioning control (validation F2) --------------------------------
    def _fail(self, msg: str) -> None:
        self.ok = False
        if self.strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=4)

    def _solve(self, A: Tensor) -> Tensor:
        """A^{-1} / A^+ through the SVD; cond(A) = s_max / s_min."""
        U, s, Vh = torch.linalg.svd(A, full_matrices=False)
        cond = float(s[0] / s[-1]) if float(s[-1]) > 0 else math.inf
        self.diagnostics["cond_A"] = cond
        if not cond <= _COND:
            self._fail(f"QI '{self.kind}': cond(A) = {cond:.3e} > {_COND:.0e} "
                       f"(n={self.basis.n}, {self.basis.gen.extra_repr()})")
        sinv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
        return (Vh.T * sinv) @ U.T

    def _check(self) -> None:
        if self.kind == "schoenberg":
            return
        A = self._A(self._tau)
        D = A @ self._lam if self.kind == "nodes" else self._lam @ A
        defect = float((D - torch.eye(D.shape[0], dtype=_DT)).abs().sum(1).max())
        lam_norm = float(self._lam.abs().sum(1).max())
        self.diagnostics.update(defect=defect, lam_norm=lam_norm)
        if not defect <= _DEFECT:
            self._fail(f"QI '{self.kind}': ||Lambda A - I||_inf = {defect:.3e} > {_DEFECT:.0e}, "
                       f"||Lambda||_inf = {lam_norm:.3e} (n={self.basis.n}, "
                       f"{self.basis.gen.extra_repr()})")

    # -- public interface ---------------------------------------------------
    def points(self) -> Tensor:
        return self._tau

    def matrix(self) -> Tensor:
        return self._lam

    def differentiable_matrix(self) -> Tensor:
        """Lambda from the current basis with autograd (points tau and theta templates are kept).

        Same arithmetic as the build, so the values equal ``matrix()`` while the shape parameters are
        those of the build; the result carries the derivative of Lambda in the shape parameters.
        """
        if self.kind == "schoenberg":
            return self._lam
        tau = self._tau
        k = self.basis.interval_index(tau)        # tau lies in [a, b]: no clamping, no clip statistics
        A = self.basis.scatter(k, self.basis.eval_on(tau, k))
        if self.kind != "theta":
            return self._solve(A)
        lam = A.new_zeros(self.N, tau.numel())
        for j, (S, R) in self.templates.items():
            lam[j + self.basis.order, S] = self._weights(A, S, R, j)
        return lam

    def apply(self, values: Tensor) -> Tensor:
        """c = Lambda v: values (..., M) -> (..., N); differentiable in values."""
        return values @ self._lam.T

    def stencil(self) -> Tuple[Tensor, Tensor]:
        """Band form (idx, w), shape (N, width): nonzero columns of Lambda; pad -1 / 0."""
        nz = self._lam != 0
        width = self.stencil_width()
        idx = torch.full((self.N, width), -1, dtype=torch.long)
        w = torch.zeros(self.N, width, dtype=_DT)
        for r in range(self.N):
            cols = nz[r].nonzero().flatten()
            idx[r, :cols.numel()] = cols
            w[r, :cols.numel()] = self._lam[r, cols]
        return idx, w

    def stencil_width(self) -> int:
        return int((self._lam != 0).sum(1).max())


def make_qi(kind: str, basis: MinimalSplineBasis, strict: bool = True) -> QIOperator:
    return QIOperator(kind, basis, strict)


def qi_fit(basis: MinimalSplineBasis, f, kind: str = "theta", strict: bool = True) -> Tensor:
    """Coefficients of the quasi-interpolant of f: c = Lambda f(tau), shape (n_basis,).

    f maps a tensor of points (M,) to values (M,); local and linear in the values of f.
    """
    Q = make_qi(kind, basis, strict)
    with torch.no_grad():
        return Q.apply(f(Q.points()))
