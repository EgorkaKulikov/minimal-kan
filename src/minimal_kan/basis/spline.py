"""Basis of minimal splines omega_j, j=-m..n-1 (docs/algorithms/basis-algorithm.md sec. 1).

One evaluation path for every generating space of ``minimal_kan.basis.generating`` and arbitrary
strictly increasing nodes. Sparse output has ONE format, ``sparse(t) -> (idx, vals)``: m+1 local
values and their column indices k..k+m on the interval I_k;
``to_dense`` scatters them. Inputs outside [a, b] are clamped to the nearest end. Convention for
derivatives: at t = a and t = b both ``deriv`` > 0 and autograd in t give the one-sided derivative from
inside; strictly outside autograd gives 0 (constant extension), while ``deriv`` > 0 returns the
derivative at the nearest end (kept for the stored results; ``KANLayer.derivative(..., outside='zero')``
gives the autograd convention). The fraction is counted (``clip_fraction``) and a RuntimeWarning is
issued once per basis when more than 1 % of the inputs of one call are outside. The statistics are skipped
under torch.func transforms (vmap, jacrev, ...), torch.compile and tracing: the evaluation then has no
data-dependent Python side effects.


For m=2 on I_k=[x_k,x_{k+1}], k=0..n-1, only omega_{k-2}, omega_{k-1}, omega_k are nonzero:
  omega_k     = K_L(u) Q'_{k+1} / (P_k Q'_{k+1} + P'_k Q_{k+1}),  u = t - x_k,
  omega_{k-2} = K_R(v) P'_{k-1} / (Q_k P'_{k-1} + Q'_k P_{k-1}),  v = x_{k+1} - t,
  omega_{k-1} = 1 - omega_k - omega_{k-2},
P_k=K_L(h_k), Q_k=K_R(h_k) -- kernels of I_k (GeneratingFunction.kernels).
These are the chain formulas (d_j = phi_j x phi'_j, a_j):
d_k.phi ~ K_L(u) and d_{k+1}.phi ~ K_R(v) on I_k, a_j = phi(x_{j+1}) +
(Q_{j+1}/Q'_{j+1}) phi'(x_{j+1}). Kernels are evaluated only inside their own
interval; H_{p!=q} and non-invariant CUSTOM use global coordinates.
Library code.
"""
from __future__ import annotations

import warnings
from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .checks import check_wronskian
from .generating import GeneratingFunction, Poly
from .higher import general_chain, general_values, polynomial_chain, polynomial_values
from .grid import check_nodes, extend_nodes, uniform

__all__ = ["MinimalSplineBasis", "to_dense"]

_DT = torch.float64
# Fraction of clamped inputs in one call above which a RuntimeWarning is issued (once per basis).
CLIP_WARN_FRACTION = 0.01


def _transformed() -> bool:
    """True under torch.func transforms, torch.compile or JIT tracing (no host synchronisation allowed)."""
    active = getattr(torch._C, "_are_functorch_transforms_active", None)
    return bool((active is not None and active()) or torch.compiler.is_compiling()
                or torch.jit.is_tracing())


def to_dense(idx: Tensor, vals: Tensor, n_basis: int) -> Tensor:
    """Dense (..., n_basis) matrix from the sparse pair (idx, vals) of ``MinimalSplineBasis.sparse``."""
    out = vals.new_zeros(*vals.shape[:-1], n_basis)
    return out.scatter(-1, idx, vals)


class MinimalSplineBasis(nn.Module):
    """omega_j for nodes x_0<...<x_n (float64); outer steps h_{-1}=h_0, h_n=h_{n-1}.

    Interface: ``sparse(t, deriv) -> (idx, vals)``, ``dense(t, deriv)`` / ``eval(t, deriv)`` ->
    (..., n+m); ``eval_on(t, k, deriv)`` on given intervals; ``chain_columns()``; ``uniform(n, a, b, gen)``.
    ``eval_sparse(t) -> (k, vals)``: interval index k and the m+1 local values (columns k..k+m).
    Quadratic values agree with the mpmath reference ``basis.reference`` to rounding (tests/library/basis).
    """

    def __init__(self, nodes: Tensor, generating: GeneratingFunction,
                 check: bool = True, *, order: int | None = None):
        super().__init__()
        check_nodes(nodes, 2)
        if order is not None and type(generating) is Poly and generating.order != order:
            generating = Poly(order)
        self.order = generating.order
        if type(self.order) is not int or self.order < 1 or (
                order is not None and (type(order) is not int or order != self.order)):
            raise ValueError("order must agree with the generating vector")
        self.gen = generating
        self.n = int(nodes.numel()) - 1
        self.register_buffer("x", nodes.detach().clone())
        self.register_buffer("x_ext", extend_nodes(self.x, self.order - 1))
        self.a, self.b = float(nodes[0]), float(nodes[-1])
        self.wronskian_report = None
        if check:
            self._check_admissibility()
        # Clamp statistics: plain Python numbers, not buffers (the forward pass mutates no module state).
        self._clip_count = 0.0
        self._total_count = 0.0
        self._clip_warned = False
        # Registered shape parameters can change after requires_grad_(True).
        self._static = not generating.is_trainable() and next(generating.parameters(), None) is None
        self._warn_shape_grad(generating)
        if self._static and self.order == 2:
            cl, cr = self._build_cache()
            self.register_buffer("_cl", cl.detach())
            self.register_buffer("_cr", cr.detach())
        self._cache_revision = generating._load_revision
        self.register_load_state_dict_pre_hook(self._check_checkpoint_grid)
        self.register_load_state_dict_post_hook(self._invalidate_cache_after_load)

    def _invalidate_cache_after_load(self, module, incompatible_keys) -> None:
        # A checkpoint can load the cache buffers even without loading the shape.
        self._cache_revision = None

    def _check_admissibility(self) -> None:
        self.wronskian_report = check_wronskian(self.gen, extend_nodes(self.x, self.order))

    @staticmethod
    def _check_checkpoint_grid(module, state_dict, prefix, local_metadata, strict,
                               missing_keys, unexpected_keys, error_msgs) -> None:
        assign = local_metadata.get("assign_to_params_buffers", False)
        if not module._static:
            # Older checkpoints saved these derived caches for a frozen generator.
            for name in ("_cl", "_cr"):
                state_dict.pop(prefix + name, None)
        for name in ("x", "x_ext"):
            key = prefix + name
            if key not in state_dict:
                continue  # Let PyTorch handle missing keys according to strict.
            loaded = state_dict[key]
            if not torch.overrides.is_tensor_like(loaded):
                continue  # Let PyTorch report invalid types.
            current = getattr(module, name)
            if loaded.shape != current.shape:
                raise RuntimeError(f"Checkpoint grid buffer {key!r} has shape {loaded.shape}; "
                                   f"expected {current.shape}. Construct the model with the same grid.")
            if loaded.is_meta or current.is_meta:
                raise RuntimeError(f"Cannot verify checkpoint grid buffer {key!r} on the meta device.")
            if assign and loaded.dtype != current.dtype:
                # Compare the original values on the CPU: torch.equal can promote unequal dtypes.
                equal = loaded.tolist() == current.tolist()
            else:
                equal = torch.equal(loaded.to(device=current.device, dtype=current.dtype), current)
            if not equal:
                raise RuntimeError(f"Checkpoint grid buffer {key!r} does not match the model grid. "
                                   "Construct the model with the same grid.")

    def _warn_shape_grad(self, gen: GeneratingFunction) -> None:
        lim = gen.SHAPE_GRAD_MIN_LH
        sc = gen.scale()
        if lim is None or self._static or sc is None:
            return
        lh = float(sc.detach()) * float((self.x[1:] - self.x[:-1]).min())
        if lh < lim:
            warnings.warn(
                f"{type(gen).__name__} (trainable): lambda*h = {lh:.3g} < {lim:g}; the shape derivative is "
                "taken through global kernels and loses accuracy here. Use LocalTrig / LocalHyp / "
                "DampedTrig / ExpRates (well conditioned at small lambda*h).", RuntimeWarning, stacklevel=3)

    @classmethod
    def uniform(cls, n: int, a: float, b: float, generating: GeneratingFunction,
                check: bool = True, *, order: int | None = None) -> "MinimalSplineBasis":
        """Basis on the uniform grid with n intervals on [a, b]."""
        return cls(uniform(n, a, b), generating, check=check, order=order)

    @property
    def n_basis(self) -> int:
        return self.n + self.order

    @property
    def is_static(self) -> bool:
        """True if basis matrices are cached for a fixed generator.

        A generator with parameters stays dynamic even while frozen.
        """
        return bool(self._static)

    # -- clamping -----------------------------------------------------------
    def _clip(self, t: Tensor) -> Tensor:
        if _transformed():
            return self._clamp(t)
        with torch.no_grad():
            outside = float(((t < self.a) | (t > self.b)).sum())
        self._clip_count += outside
        self._total_count += float(t.numel())
        if (not self._clip_warned and t.numel() > 0
                and outside > CLIP_WARN_FRACTION * t.numel()):
            self._clip_warned = True
            warnings.warn(
                f"{100.0 * outside / t.numel():.1f}% of the inputs lie outside [{self.a:g}, {self.b:g}] "
                "and are clamped to the boundary (zero gradient there). Normalize the inputs; "
                "clip_fraction() reports the running fraction. Warned once per basis "
                "(reset_clip_stats() re-arms it).", RuntimeWarning, stacklevel=3)
        return self._clamp(t)

    def _clamp(self, t: Tensor) -> Tensor:
        # gradient 1 on [a, b] including the ends, 0 outside, independently of how torch.clamp
        # splits the gradient at ties (it differs between torch versions; review NU-07)
        inside = (t >= self.a) & (t <= self.b)
        return torch.where(inside, t, t.detach().clamp(self.a, self.b))

    def clip_fraction(self) -> float:
        """Running fraction of clamped inputs (0.0 before the first call)."""
        return self._clip_count / self._total_count if self._total_count > 0 else 0.0

    def reset_clip_stats(self) -> None:
        self._clip_count = 0.0
        self._total_count = 0.0
        self._clip_warned = False

    # -- cache over intervals ---------------------------------------------
    def _edge_kernels(self):
        """P, P', Q, Q' of I_{-1}..I_n (array position i <-> k = i-1)."""
        l, r = self.x_ext[:-1], self.x_ext[1:]
        h = r - l
        P, Q = self.gen.kernels(l, r, h, h, 0)
        dP, dQ = self.gen.kernels(l, r, h, h, 1)
        return P, dP, Q, dQ

    def _build_cache(self) -> Tuple[Tensor, Tensor]:
        P, dP, Q, dQ = self._edge_kernels()
        n = self.n
        Pk, dPk, Qk, dQk = P[1:n + 1], dP[1:n + 1], Q[1:n + 1], dQ[1:n + 1]
        Qn, dQn = Q[2:n + 2], dQ[2:n + 2]      # Q_{k+1}
        Pp, dPp = P[0:n], dP[0:n]              # P_{k-1}
        cl = dQn / (Pk * dQn + dPk * Qn)
        cr = dPp / (Qk * dPp + dQk * Pp)
        return cl, cr

    def _cache(self) -> Tuple[Tensor, Tensor]:
        if not self._static:
            return self._build_cache()
        revision = self.gen._load_revision
        if self._cache_revision != revision:
            # These buffers outlive this evaluation, including calls made in inference mode.
            with torch.inference_mode(False), torch.no_grad():
                self._cl, self._cr = self._build_cache()
            self._cache_revision = revision
        return self._cl, self._cr

    # -- evaluation ---------------------------------------------------------
    def interval_index(self, t: Tensor) -> Tensor:
        """k with t in [x_k, x_{k+1}); t=b -> n-1. Not part of the graph."""
        with torch.no_grad():
            inner = self.x[1:self.n].contiguous()
            return torch.searchsorted(inner, t.detach().contiguous(), right=True)

    def eval_on(self, t: Tensor, k: Tensor, deriv: int = 0) -> Tensor:
        """(omega_{k-m}, ..., omega_k)^{(deriv)} at t on the given I_k."""
        if self.order != 2:
            if type(deriv) is not int or not 0 <= deriv <= self.order:
                raise ValueError("deriv must be between zero and order")
            if type(self.gen) is Poly:
                return polynomial_values(self.x_ext, t, k, self.order, deriv)
            return general_values(self.gen, self.x_ext, t, k, deriv)
        if deriv not in (0, 1, 2):
            raise ValueError("deriv must be 0, 1 or 2")
        cl, cr = self._cache()
        l, r = self.x[k], self.x[k + 1]
        KL, KR = self.gen.kernels(l, r, t - l, r - t, deriv)
        wk = KL * cl[k]
        wm2 = KR * cr[k] * (-1.0) ** deriv
        wm1 = (1.0 if deriv == 0 else 0.0) - wk - wm2
        return torch.stack([wm2, wm1, wk], dim=-1)

    def eval_sparse(self, t: Tensor, deriv: int = 0) -> Tuple[Tensor, Tensor]:
        """(k, vals): vals (..., m+1) belong to columns k..k+m (j = k-m..k)."""
        t = self._clip(torch.as_tensor(t, dtype=_DT))
        k = self.interval_index(t)
        return k, self.eval_on(t, k, deriv)

    def sparse(self, t: Tensor, deriv: int = 0) -> Tuple[Tensor, Tensor]:
        """(idx, vals), both (..., m+1): the nonzero values and their columns k..k+m."""
        k, vals = self.eval_sparse(t, deriv)
        return k[..., None] + torch.arange(self.order + 1), vals

    def scatter(self, k: Tensor, vals: Tensor) -> Tensor:
        idx = k[..., None] + torch.arange(self.order + 1)
        return to_dense(idx, vals, self.n_basis)

    def dense(self, t: Tensor, deriv: int = 0) -> Tensor:
        """Dense (..., n+m) matrix of omega_j^{(deriv)}(t)."""
        return self.scatter(*self.eval_sparse(t, deriv))

    def eval(self, t: Tensor = None, deriv: int = 0):
        """Dense (..., n+m) matrix; eval() without t is nn.Module.eval()."""
        if t is None:
            return super().eval()
        return self.scatter(*self.eval_sparse(t, deriv))

    def forward(self, t: Tensor, deriv: int = 0) -> Tensor:
        return self.eval(t, deriv)

    def chain_columns(self) -> Tuple[Tensor, Tensor]:
        """Local chain columns (A, c): A (n,m+1,m+1), A[k,i] = a_{k-m+i} in the frame
        with origin c[k]; on I_k: sum_i omega_{k-m+i}^{(d)}(t) A[k,i] = phi^{(d)}(t-c[k]).

        Shift-invariant families: c[k] = x_k, columns gen.chain_column(s0, g)
        (TE, EP: forms without e^{+rate*h}, docs/algorithms/stable-chain-columns.md).
        Otherwise (H_{p!=q}, CUSTOM): c = 0, global phi(x_{j+1}) (moderate rate*h).
        """
        if self.order != 2:
            if type(self.gen) is Poly:
                return polynomial_chain(self.x_ext, self.order)
            return general_chain(self.gen, self.x_ext)[0], self.x.new_zeros(self.n)
        n, xe = self.n, self.x_ext              # xe[i] <-> x_{i-1}
        j = torch.arange(n)[:, None] + torch.arange(-2, 1)[None, :]
        xj1 = xe[j + 2]                         # x_{j+1}
        if self.gen.shift_invariant:
            c = self.x[:n]
            return self.gen.chain_column(xj1 - c[:, None], xe[j + 3] - xj1), c
        _, _, Q, dQ = self._edge_kernels()      # position i <-> I_{i-1}
        beta = (Q / dQ)[j + 2].unsqueeze(-1)    # Q_{j+1}/Q'_{j+1}
        A = self.gen.phi(xj1, 0) + beta * self.gen.phi(xj1, 1)
        return A, torch.zeros(n, dtype=_DT)

    def extra_repr(self) -> str:
        return f"n={self.n}, [{self.a:g},{self.b:g}]"


