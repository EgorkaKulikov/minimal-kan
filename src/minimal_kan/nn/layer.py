"""KAN layer on quadratic minimal splines.

    y_q = sum_p f_{q,p}(z_p) [ + w_{q,p} b(z_p) ],   f_{q,p} = sum_j c_{q,p,j} omega_j.

Edges are given by ``EdgeSpec`` (one spec for all edges, one per input, or an n_out x n_in matrix):
each edge may have its own generating space and grid. Edges with the same generating object and nodes
share one basis, evaluated once per input column; three nonzero basis values per point are contracted
with the coefficients (no dense (n_out, n_in, N) tensor per point).

Parametrisations: 'coef' (trainable c) and 'nodal' (trainable v = f(tau), c = Lambda v; Lambda is a
buffer rebuilt automatically when a trainable shape parameter of its basis has changed, and with a
trainable shape and autograd enabled Lambda is recomputed in the graph, so the gradient in the shape
parameter includes d Lambda / d shape).

Options: ``base`` (SiLU edge term or a whole-input residual),
``base_clamp`` (clamped or raw input), ``base_init``
('xavier' U(+-sqrt(6/(n_in+n_out))) or 'normal' N(0, sigma^2)), ``init`` (InitConfig, layout 'edge' or
'group').

Inputs outside the interval of an edge are clamped by its basis (the spline part is constant beyond
the ends); ``clip_fraction`` reports the running fraction.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.basis.spline import MinimalSplineBasis, _SplineModule
from minimal_kan.fit.qi import make_qi

from ._ops import contract, silu_d
from .edge_spec import EdgeSpec, edge_grid, group_edges
from .init import InitConfig, draw_harmonics, eval_harmonics, project_to_basis

__all__ = ["KANLayer", "BASE_INITS"]

_DT = torch.float64
BASE_INITS = ("xavier", "normal")
# Stable checkpoint codes; zero denotes coefficients, not a nodal operator.
_QI_CODE = {"theta": 1, "schoenberg": 2, "interp": 3, "nodes": 4}
_GENERATOR_ALIASES = "_generator_aliases_v1"


def _generator_aliases(bases) -> Tensor:
    """Assign generator IDs by order of first use, independent of object addresses."""
    seen = {}
    return torch.tensor([seen.setdefault(id(basis.gen), len(seen)) for basis in bases], dtype=torch.long)


def _check_generator_aliases(module, state_dict, prefix, *_) -> None:
    key = prefix + _GENERATOR_ALIASES
    expected = getattr(module, _GENERATOR_ALIASES)
    if key not in state_dict:
        # Legacy checkpoints did not record which bases shared a generator.
        state_dict[key] = expected
        return
    saved = state_dict[key]
    if (not torch.is_tensor(saved) or saved.is_meta or expected.is_meta
            or saved.dtype != expected.dtype or not torch.equal(saved.to(expected.device), expected)):
        raise RuntimeError(f"Checkpoint generator sharing buffer {key!r} does not match the model. "
                           "Construct the model with the same shared generating objects.")


def _make_base(base) -> Optional[nn.Module]:
    if base is None or base is False:
        return None
    if base is True or base == "silu":
        return nn.SiLU()
    if isinstance(base, nn.Module):
        return base.double()
    raise ValueError(f"base must be None, 'silu' or an nn.Module, got {base!r}")


class KANLayer(_SplineModule):
    """Minimal-spline KAN layer n_in -> n_out.

    Args:
      n_in, n_out  : widths.
      edges        : EdgeSpec | list of n_in EdgeSpec | n_out x n_in matrix of EdgeSpec.
      base         : None (no base term), 'silu' or an nn.Module. SiLU adds w_{q,p} b(z_p) to each
                     edge; other modules act on the whole input and are separate from the spline edges.
                     A supplied module is registered as-is and converted in place to float64.
      base_clamp   : apply b to the input clamped to each edge's interval (True) or to the raw input.
                     With different intervals per output, b is evaluated separately for each output
                     row; custom stateful modules therefore receive separate calls.
      base_init    : 'xavier' (uniform, gain 1) or 'normal' (N(0, sigma^2)) for w.
      init         : InitConfig; default InitConfig('coef', 0.1, layout='edge').
      basis_cache  : dict shared between layers: equal (generating object, nodes) -> one basis object
                     (clamp statistics are then aggregated over those layers).
    Trainable parameters: one tensor per group of edges (``params``), w (``w_base``) if base is set,
    and trainable shape parameters of the generating functions.
    """

    def __init__(self, n_in: int, n_out: int, edges, *, base=None, base_clamp: bool = True,
                 base_init: str = "xavier", init: Optional[InitConfig] = None,
                 basis_cache: Optional[Dict] = None):
        super().__init__()
        self.n_in, self.n_out = int(n_in), int(n_out)
        if base_init not in BASE_INITS:
            raise ValueError(f"base_init must be one of {BASE_INITS}, got {base_init!r}")
        self.init = init if init is not None else InitConfig(scheme="coef", sigma=0.1)
        self.base_clamp, self.base_init = bool(base_clamp), base_init
        self.grid = edge_grid(edges, self.n_in, self.n_out)
        bases, groups = group_edges(self.grid)
        bkeys = list(bases)
        blist = []
        for key, (s, _) in bases.items():
            B = basis_cache.get(key) if basis_cache is not None else None
            if B is None:
                B = MinimalSplineBasis(s.nodes, s.generating, s.check)
                if basis_cache is not None:
                    basis_cache[key] = B
            elif s.check and B.wronskian_report is None:
                B._check_admissibility()
            blist.append(B)
        self.bases = nn.ModuleList(blist)
        self.register_buffer(_GENERATOR_ALIASES, _generator_aliases(self.bases))
        self.register_load_state_dict_pre_hook(_check_generator_aliases)
        self._binp = [ps for _, ps in bases.values()]
        for bi, columns in enumerate(self._binp):
            self.register_buffer(f"_inputs{bi}", torch.tensor(columns), persistent=False)
        self.params = nn.ParameterList()
        self._meta, self._where, self._qi_key, self._qi_ops = [], {}, {}, {}
        for g, (s, eg) in enumerate(groups.values()):
            bi = bkeys.index(s.basis_key())
            self._meta.append((bi, s.param, s.qi_kind))
            for r, qp in enumerate(eg):
                self._where[qp] = (g, r)
            self.register_buffer(f"_q{g}", torch.tensor([q for q, _ in eg]))
            self.register_buffer(f"_c{g}", torch.tensor([self._binp[bi].index(p) for _, p in eg]))
            self.register_buffer(f"_lam{g}", torch.zeros(0, dtype=_DT))
            self.register_buffer(f"_tau{g}", torch.zeros(0, dtype=_DT))
            self._set_qi(g)
            M = (getattr(self, f"_lam{g}").shape[1] if s.param == "nodal"
                 else self.bases[bi].n_basis)
            self.params.append(nn.Parameter(torch.zeros(len(eg), M, dtype=_DT)))
        self.register_buffer("_topology", torch.tensor([
            [self._checkpoint_edge(q, p) for p in range(self.n_in)] for q in range(self.n_out)
        ], dtype=torch.long))
        self.base_fun = _make_base(base)
        if self.base_fun is not None:
            self.w_base = nn.Parameter(torch.zeros(self.n_out, self.n_in, dtype=_DT))
            lo = [self.grid[0][p].a for p in range(self.n_in)]
            hi = [self.grid[0][p].b for p in range(self.n_in)]
            if self.base_clamp and any(self.grid[q][p].a != lo[p] or self.grid[q][p].b != hi[p]
                                       for q in range(self.n_out) for p in range(self.n_in)):
                lo = [[self.grid[q][p].a for p in range(self.n_in)] for q in range(self.n_out)]
                hi = [[self.grid[q][p].b for p in range(self.n_in)] for q in range(self.n_out)]
            # Keep the original vector buffers and matrix-product path when intervals are shared.
            self.register_buffer("_lo", torch.tensor(lo, dtype=_DT))
            self.register_buffer("_hi", torch.tensor(hi, dtype=_DT))
        else:
            self.register_parameter("w_base", None)
        self.init_projection_resid: Optional[float] = None
        self.reset_parameters()
        self.register_load_state_dict_pre_hook(self._check_checkpoint_topology)
        self.register_load_state_dict_post_hook(self._invalidate_qi_after_load)

    def _checkpoint_edge(self, q: int, p: int) -> Tuple[int, int, int]:
        g, _ = self._where[q, p]
        bi, param, kind = self._meta[g]
        return g, bi, _QI_CODE[kind] if param == "nodal" else 0

    @staticmethod
    def _check_checkpoint_topology(module, state_dict, prefix, local_metadata, strict,
                                   missing_keys, unexpected_keys, error_msgs) -> None:
        routing = [f"_{axis}{g}" for g in range(len(module._meta)) for axis in ("q", "c")]
        for name in ("_topology", *routing):
            key = prefix + name
            expected = getattr(module, name)
            if key not in state_dict:
                if name == "_topology":
                    # Legacy checkpoints only recorded the _q and _c routing buffers.
                    state_dict[key] = expected
                continue
            saved = state_dict[key]
            if (not torch.is_tensor(saved) or saved.is_meta or expected.is_meta
                    or saved.dtype != expected.dtype or not torch.equal(saved.to(expected.device), expected)):
                raise RuntimeError(f"Checkpoint topology buffer {key!r} does not match the model. "
                                   "Construct the layer with the same edge grouping and parametrisation.")

    @property
    def has_base(self) -> bool:
        return self.base_fun is not None

    # -- quasi-interpolation for 'nodal' -------------------------------------------------
    def _shape_key(self, bi: int):
        basis = self.bases[bi]
        revision = basis.gen._load_revision
        # Registered shape parameters stay dynamic even while frozen.
        if basis.is_static:
            return revision
        return (revision, *(float(v.detach()) for v in basis.gen.shape_params().values()))

    def _invalidate_qi_after_load(self, module, incompatible_keys) -> None:
        # A checkpoint can load a shape without a matching Lambda, even for a fixed generator.
        # The Python cache keys and QI templates are not serialized with it.
        self._qi_key.clear()

    def _set_qi(self, g: int):
        bi, param, kind = self._meta[g]
        if param != "nodal":
            return
        # Cache tensors outlive the forward pass. Inference tensors cannot be
        # saved for backward when the model subsequently resumes training.
        with torch.inference_mode(False), torch.no_grad():
            Q = make_qi(kind, self.bases[bi])
            setattr(self, f"_lam{g}", Q.matrix().detach().clone())
            setattr(self, f"_tau{g}", Q.points().detach().clone())
        self._qi_key[g] = self._shape_key(bi)
        self._qi_ops[g] = Q

    @torch.no_grad()
    def rebuild_qi(self) -> None:
        """Recompute Lambda and tau from the current shape parameters (v kept)."""
        for g in range(len(self._meta)):
            self._set_qi(g)

    def _refresh_qi(self, g: int) -> bool:
        bi, param, _ = self._meta[g]
        if param != "nodal":
            return False
        key = self._shape_key(bi)
        # QIOperator also holds unregistered tensors used by differentiable_matrix.
        if (self._qi_key.get(g) != key
                or self._qi_ops[g].points().device != self.bases[bi].x.device):
            self._set_qi(g)
        return not self.bases[bi].is_static

    def _coef(self, g: int) -> Tensor:
        P = self.params[g]
        bi, param, _ = self._meta[g]
        if param != "nodal":
            return P
        if (self._refresh_qi(g) and torch.is_grad_enabled()
                and self.bases[bi].gen.is_trainable()):
            return P @ self._qi_ops[g].differentiable_matrix().T
        return P @ getattr(self, f"_lam{g}").T

    # -- initialisation -------------------------------------------------------------------
    @torch.no_grad()
    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Initialise by ``self.init`` (coefficients first, then the base weights)."""
        cfg = self.init
        if cfg.scheme == "coef":
            if cfg.layout == "group":
                for P in self.params:
                    P.normal_(0.0, cfg.sigma, generator=generator)
            else:
                W = max(P.shape[1] for P in self.params)
                R = torch.empty(self.n_out, self.n_in, W, dtype=_DT).normal_(
                    0.0, cfg.sigma, generator=generator)
                for (q, p), (g, r) in self._where.items():
                    self.params[g][r].copy_(R[q, p, :self.params[g].shape[1]])
            self.init_projection_resid = None
        else:
            self._init_function(generator)
        if self.has_base:
            if self.base_init == "xavier":
                bound = (6.0 / (self.n_in + self.n_out)) ** 0.5
                self.w_base.uniform_(-bound, bound, generator=generator)
            else:
                self.w_base.normal_(0.0, cfg.sigma, generator=generator)

    def _init_function(self, generator) -> None:
        """Every edge starts from g_0 (basis-independent); 'coef' edges get its LSQ projection."""
        cfg = self.init
        s0 = self.grid[0][0]
        alpha, beta = draw_harmonics(self.n_out, self.n_in, cfg, s0.n, _DT, generator)
        resid = 0.0
        for g, (bi, param, _) in enumerate(self._meta):
            eg = [qp for qp, (gg, _) in sorted(self._where.items(), key=lambda kv: kv[1][1])
                  if gg == g]
            s = self.grid[eg[0][0]][eg[0][1]]
            t_fit = torch.linspace(s.a, s.b, cfg.n_fit, dtype=_DT)
            G = eval_harmonics(t_fit, alpha, beta, s.a, s.b)              # (T, n_out, n_in)
            std = G.std(dim=0).clamp_min(1e-300)                          # (n_out, n_in)
            qs = torch.tensor([q for q, _ in eg])
            ps = torch.tensor([p for _, p in eg])
            scale = cfg.sigma / std[qs, ps]                               # (E,)
            if param == "nodal":
                tau = getattr(self, f"_tau{g}")
                V = eval_harmonics(tau, alpha, beta, s.a, s.b)[:, qs, ps] * scale
                self.params[g].copy_(V.T)
            else:
                coef, rel = project_to_basis(self.bases[bi], G[:, qs, ps] * scale, t_fit)
                self.params[g].copy_(coef)
                resid = max(resid, rel)
        self.init_projection_resid = resid

    @torch.no_grad()
    def init_from_function(self, fn, zero_base: bool = True) -> None:
        """fn(t) for all edges or fn[q][p](t). 'coef': c = theta-projection of fn; 'nodal': v = fn(tau)."""
        theta = {}
        for (q, p), (g, r) in self._where.items():
            f = fn if callable(fn) else fn[q][p]
            bi, param, _ = self._meta[g]
            if param == "nodal":
                self.params[g][r] = f(getattr(self, f"_tau{g}"))
            else:
                if bi not in theta:
                    theta[bi] = make_qi("theta", self.bases[bi])
                Q = theta[bi]
                self.params[g][r] = Q.apply(f(Q.points()))
        if self.has_base and zero_base:
            self.w_base.zero_()

    # -- evaluation -----------------------------------------------------------------------
    def _base(self, z: Tensor, d: int, q: int = 0, p: Optional[int] = None) -> Tensor:
        """Residual on the full input, or pointwise SiLU for input p of output q."""
        if self.base_clamp:
            lo = self._lo if self._lo.ndim == 1 else self._lo[q]
            hi = self._hi if self._hi.ndim == 1 else self._hi[q]
            if p is not None:
                lo, hi = lo[p], hi[p]
            inside = (z >= lo) & (z <= hi)
            # gradient 1 on [lo, hi] including the ends, 0 outside, independently of how torch.clamp
            # splits the gradient at ties (it differs between torch versions; review NU-07)
            z = torch.where(inside, z, torch.clamp(z.detach(), min=lo, max=hi))
        if d == 0:
            if p is not None:
                return torch.nn.functional.silu(z)
            # The clamp produces a new tensor; without it, an in-place base must
            # not write through to the caller's input (which may be an autograd leaf).
            if not self.base_clamp and (type(self.base_fun) is not nn.SiLU or self.base_fun.inplace):
                z = z.clone()
            out = self.base_fun(z)
        elif type(self.base_fun) is nn.SiLU:
            out = silu_d(z, d)
        else:
            raise ValueError("derivatives of the base term are implemented for SiLU only")
        if d > 0 and self.base_clamp:
            out = out * inside.to(out.dtype)
        return out

    def _eval(self, z: Tensor, d: int, spline_mask: bool = False) -> Tensor:
        z = torch.as_tensor(z, dtype=_DT)
        if z.shape[-1] != self.n_in:
            raise ValueError(f"expected input (..., {self.n_in}), got {tuple(z.shape)}")
        ev = []
        for bi, B in enumerate(self.bases):
            zb = z.index_select(-1, getattr(self, f"_inputs{bi}"))
            k, vals = B.eval_sparse(zb, d)
            if spline_mask and d > 0:
                vals = vals * ((zb >= B.a) & (zb <= B.b)).to(vals.dtype).unsqueeze(-1)
            ev.append((k, vals))
        y = z.new_zeros(*z.shape[:-1], self.n_out)
        for g, (bi, _, _) in enumerate(self._meta):
            k, vals = ev[bi]
            c = getattr(self, f"_c{g}")
            out = contract(self._coef(g), k[..., c], vals[..., c, :])
            y = y.index_add(y.dim() - 1, getattr(self, f"_q{g}"), out)
        if self.has_base:
            if not self.base_clamp or self._lo.ndim == 1:
                y = y + self._base(z, d) @ self.w_base.T
            else:
                # Process one output row at a time instead of expanding to (..., n_out, n_in).
                residual = torch.stack([
                    (self._base(z, d, q) * self.w_base[q]).sum(-1)
                    for q in range(self.n_out)
                ], dim=-1)
                y = y + residual
        return y

    def forward(self, z: Tensor) -> Tensor:
        """z (..., n_in) -> (..., n_out)."""
        return self._eval(z, 0)

    def derivative(self, z: Tensor, deriv: int = 1, outside: str = "boundary") -> Tensor:
        """sum_p f_{q,p}^{(deriv)}(z_p) [+ w_{q,p} b^{(deriv)}(z_p)].

        On [a, b] (ends included, one-sided from inside) it equals the autograd derivative of
        ``forward``. Strictly outside the interval of an edge the spline part is constant:
        outside='zero' gives its derivative 0 (= autograd), outside='boundary' (default, the stored
        results) the derivative at the nearest end. The base term is the same in both.
        """
        if outside not in ("boundary", "zero"):
            raise ValueError(f"outside must be 'boundary' or 'zero', got {outside!r}")
        if outside == "boundary":
            return self._eval(z, deriv)
        return self._eval(z, deriv, spline_mask=True)

    def edge_function(self, q: int, p: int, t: Tensor, deriv: int = 0, *, include_base: bool = True) -> Tensor:
        """Spline edge (q, p), with the SiLU term unless ``include_base=False``.

        Other base modules are whole-input residuals, not edge functions.
        Request the spline alone explicitly when such a module is present.
        """
        if include_base and self.has_base and type(self.base_fun) is not nn.SiLU:
            raise ValueError("edge decomposition is not defined for a custom base; use include_base=False "
                             "to inspect the spline edges")
        g, r = self._where[(q, p)]
        t = torch.as_tensor(t, dtype=_DT)
        k, vals = self.bases[self._meta[g][0]].eval_sparse(t, deriv)
        f = (self._coef(g)[r][k.unsqueeze(-1) + torch.arange(3, device=k.device)] * vals).sum(-1)
        if include_base and self.has_base:
            f = f + self.w_base[q, p] * self._base(t, deriv, q, p)
        return f

    def edge_functions(self, t: Tensor, *, include_base: bool = True) -> Tensor:
        """All edges on points t (T,): (T, n_out, n_in). See ``edge_function`` for the base term."""
        t = torch.as_tensor(t, dtype=_DT)
        return torch.stack([torch.stack([self.edge_function(q, p, t, include_base=include_base)
                                         for p in range(self.n_in)], -1)
                            for q in range(self.n_out)], -2)

    # -- inspection -----------------------------------------------------------------------
    def _grid_of(self, Ts: List[Tensor]) -> Tensor:
        W = max(T.shape[1] for T in Ts)
        out = Ts[0].new_zeros(self.n_out, self.n_in, W)
        for (q, p), (g, r) in self._where.items():
            out[q, p, :Ts[g].shape[1]] = Ts[g][r]
        return out

    def coefficients(self) -> Tensor:
        """Effective c, (n_out, n_in, N_max); zero-padded if N differs between edges."""
        return self._grid_of([self._coef(g) for g in range(len(self._meta))])

    @property
    def coef(self) -> Tensor:
        """Alias of ``coefficients()``."""
        return self.coefficients()

    def nodal_values(self) -> Tensor:
        """v, (n_out, n_in, M_max); only for layers whose edges are all 'nodal'."""
        if any(m[1] != "nodal" for m in self._meta):
            raise ValueError("nodal_values: all edges must have param='nodal'")
        return self._grid_of(list(self.params))

    def nodal_points(self, q: int, p: int) -> Tensor:
        g, _ = self._where[(q, p)]
        if self._meta[g][1] != "nodal":
            raise ValueError("nodal_points: the edge is not 'nodal'")
        return self.group_tau(g)

    def lam_matrix(self, q: int, p: int) -> Tensor:
        g, _ = self._where[(q, p)]
        self._refresh_qi(g)
        return getattr(self, f"_lam{g}")

    def edge_spec(self, q: int, p: int) -> EdgeSpec:
        return self.grid[q][p]

    def basis_of(self, q: int, p: int) -> MinimalSplineBasis:
        g, _ = self._where[(q, p)]
        return self.bases[self._meta[g][0]]

    # -- edge bookkeeping: edges with the same basis and parametrisation form one group ------
    def edge_slot(self, q: int, p: int) -> Tuple[int, int]:
        """(group, row) of edge (q, p): its coefficients (or nodal values) are ``params[group][row]``."""
        return self._where[(q, p)]

    def edge_slots(self) -> Iterator[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """((q, p), (group, row)) of every edge, in the layer's own order."""
        return iter(self._where.items())

    def group_basis(self, g: int) -> MinimalSplineBasis:
        """Basis shared by the edges of group ``g``."""
        return self.bases[self._meta[g][0]]

    def edge_basis(self, q: int, p: int) -> MinimalSplineBasis:
        """Basis of edge (q, p) (same as ``basis_of``)."""
        return self.basis_of(q, p)

    @torch.no_grad()
    def set_edge_coefficients(self, q: int, p: int, coefficients: Tensor, *,
                              basis: MinimalSplineBasis) -> None:
        """Copy a coefficient vector into a 'coef' edge without replacing its parameter.

        ``basis`` must be the same object as ``edge_basis(q, p)``; coefficients
        for another basis are not converted. Nodal edges are not supported.
        """
        g, r = self.edge_slot(q, p)
        if self._meta[g][1] != "coef":
            raise ValueError(f"edge ({q}, {p}): set_edge_coefficients requires param='coef'")
        if basis is not self.edge_basis(q, p):
            raise ValueError(f"edge ({q}, {p}): basis must be the edge's own basis")
        if coefficients.shape != (basis.n_basis,):
            raise ValueError(f"edge ({q}, {p}): expected a coefficient vector of length {basis.n_basis}, "
                             f"got shape {tuple(coefficients.shape)}")
        self.params[g][r].copy_(coefficients)

    def group_tau(self, g: int) -> Tensor:
        """Points of the quasi-interpolation operator of group ``g`` (empty for param='coef')."""
        self._refresh_qi(g)
        return getattr(self, f"_tau{g}")

    def n_trainable(self) -> int:
        return sum(P.numel() for P in self.parameters() if P.requires_grad)

    def n_spline_coefficients(self) -> int:
        return sum(P.numel() for P in self.params)

    def _unique_bases(self):
        seen = {}
        for B in self.bases:
            seen.setdefault(id(B), B)
        return list(seen.values())

    def clip_fraction(self) -> float:
        """Running fraction of clamped inputs over the bases of the layer."""
        clipped = sum(B._clip_count for B in self._unique_bases())
        total = sum(B._total_count for B in self._unique_bases())
        return clipped / total if total > 0 else 0.0

    def reset_clip_stats(self) -> None:
        for B in self._unique_bases():
            B.reset_clip_stats()

    def extra_repr(self) -> str:
        return (f"n_in={self.n_in}, n_out={self.n_out}, bases={len(self.bases)}, "
                f"groups={len(self._meta)}, base={self.has_base}, params={self.n_trainable()}")
