"""Fused sparse forward/backward for edge layers with locally supported bases (protocol T-ML-12c-p1).

An edge layer y_q = sum_p sum_j c[q, p, idx[b,p,j]] * v[b,p,j], where for every input only m basis
functions are nonzero (m = 3 for quadratic minimal splines, k + 1 for B-splines of degree k).
``evaluator(x) -> (vals, dvals, idx)`` returns the m nonzero values, their derivatives in x and their
column indices, each of shape (B, n_in, m). Forward gathers m coefficients per input and edge; backward
scatters the coefficient gradient with ``index_add`` (cost O(B * n_in * m * n_out), independent of K)
and forms the input gradient from dvals.
"""
from __future__ import annotations

import torch


class _LocalFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coef, evaluator):
        with torch.no_grad():
            vals, dvals, idx = evaluator(x)
        n_out, n_in, K = coef.shape
        cp = coef.permute(1, 2, 0)                                   # (n_in, K, n_out)
        p_idx = torch.arange(n_in, device=x.device).view(1, n_in, 1).expand_as(idx)
        c_sel = cp[p_idx, idx]                                       # (B, n_in, m, n_out)
        out = torch.einsum("bpjq,bpj->bq", c_sel, vals)
        ctx.save_for_backward(vals, dvals, idx, c_sel)
        ctx.K = K
        return out

    @staticmethod
    def backward(ctx, g):
        vals, dvals, idx, c_sel = ctx.saved_tensors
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
    return _LocalFused.apply(x, coef, evaluator)
