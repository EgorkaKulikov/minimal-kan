"""Fused sparse forward/backward for edge layers with locally supported bases.

An edge layer y_q = sum_p sum_j c[q, p, idx[b,p,j]] * v[b,p,j], where for every input only m basis
functions are nonzero (m = 3 for quadratic minimal splines, k + 1 for B-splines of degree k).
``evaluator(x, need_d) -> (vals, dvals, idx)`` returns the m nonzero values, their derivatives in x
(``None`` when ``need_d`` is False) and their column indices, each of shape (B, n_in, m).

Forward gathers m coefficients per input and edge; backward scatters the coefficient gradient with
``index_add`` (cost O(B * n_in * m * n_out), independent of K) and forms the input gradient from dvals.

p2 (critic m1): derivatives of the basis are evaluated only when the input gradient is needed. Under
``torch.no_grad`` (inference) or when neither x nor coef requires grad, a plain gather + contraction
without autograd bookkeeping and without derivatives is used.
"""
from __future__ import annotations

import torch


def _contract(coef, vals, idx):
    n_out, n_in, K = coef.shape
    cp = coef.permute(1, 2, 0)                                   # (n_in, K, n_out)
    p_idx = torch.arange(n_in, device=idx.device).view(1, n_in, 1).expand_as(idx)
    c_sel = cp[p_idx, idx]                                       # (B, n_in, m, n_out)
    return torch.einsum("bpjq,bpj->bq", c_sel, vals), c_sel


class _LocalFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coef, evaluator):
        need_d = bool(ctx.needs_input_grad[0])
        with torch.no_grad():
            vals, dvals, idx = evaluator(x, need_d)
            out, c_sel = _contract(coef, vals, idx)
        if dvals is None:
            dvals = vals.new_zeros(0)
        ctx.save_for_backward(vals, dvals, idx, c_sel, x, coef)
        ctx.evaluator = evaluator
        ctx.K = coef.shape[2]
        return out

    @staticmethod
    def backward(ctx, g):
        vals, dvals, idx, c_sel, x, coef = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Rebuild the needed intermediates with a graph only for higher-order AD.
            vals, dvals, idx = ctx.evaluator(x, ctx.needs_input_grad[0])
            if ctx.needs_input_grad[0]:
                n_in = coef.shape[1]
                p_idx = torch.arange(n_in, device=idx.device).view(1, n_in, 1).expand_as(idx)
                c_sel = coef.permute(1, 2, 0)[p_idx, idx]
        B, n_in, m = idx.shape
        n_out = g.shape[1]
        K = ctx.K
        gx = gc = None
        if ctx.needs_input_grad[0]:
            gx = torch.einsum("bq,bpjq,bpj->bp", g, c_sel, dvals)
        if ctx.needs_input_grad[1]:
            flat = (torch.arange(n_in, device=idx.device).view(1, n_in, 1) * K + idx).reshape(-1)
            contrib = (vals.unsqueeze(-1) * g.view(B, 1, 1, n_out)).reshape(-1, n_out)
            acc = torch.zeros(n_in * K, n_out, dtype=g.dtype, device=g.device)
            acc.index_add_(0, flat, contrib)
            gc = acc.view(n_in, K, n_out).permute(2, 0, 1).contiguous()
        return gx, gc, None


def local_fused(x: torch.Tensor, coef: torch.Tensor, evaluator) -> torch.Tensor:
    """y (B, n_out) = sum_p sum_j coef[q, p, idx[b, p, j]] * vals[b, p, j] for a locally supported basis.

    ``coef`` is (n_out, n_in, K); ``evaluator(x, need_d) -> (vals, dvals, idx)`` (see module docstring).
    Differentiable in ``x`` and ``coef`` with a sparse backward pass."""
    if not torch.is_grad_enabled() or not (x.requires_grad or coef.requires_grad):
        vals, _, idx = evaluator(x, False)
        return _contract(coef, vals, idx)[0]
    return _LocalFused.apply(x, coef, evaluator)
