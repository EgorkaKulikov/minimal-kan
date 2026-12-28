"""Wronskian check: W = rho' sigma'' - sigma' rho''.

Built-in families use the analytic `wronskian_bound`.
A custom generating vector function is checked numerically: 16 Gauss--Legendre points
on each interval of the extended grid, together with all knots. A numerical check does NOT
prove nondegeneracy (a zero may lie between the sampling points).
"""
from __future__ import annotations

import math
import warnings
from typing import Dict

import numpy as np
import torch
from torch import Tensor

__all__ = ["wronskian_values", "check_wronskian", "chain_denominators"]

# Relative chain denominator rho_k = |P_k Q'_{k+1} + P'_k Q_{k+1}| / (|P_k Q'_{k+1}| + |P'_k Q_{k+1}|):
# below CHAIN_ERROR the basis is degenerate (resonance), below CHAIN_WARN nearly degenerate.
CHAIN_ERROR = 1e-6
CHAIN_WARN = 1e-3


def wronskian_values(gen, t: Tensor) -> Tensor:
    with torch.no_grad():
        if gen.order != 2:
            return torch.linalg.det(torch.stack([gen.phi(t, d) for d in range(gen.order + 1)], -2))
        d1, d2 = gen.phi(t, 1), gen.phi(t, 2)
        return d1[..., 1] * d2[..., 2] - d1[..., 2] * d2[..., 1]


def chain_denominators(gen, x_ext: Tensor) -> np.ndarray:
    """rho_k for each pair of adjacent intervals (nan: non-finite terms; 0: zero denominator,
    including when both products underflow to zero).

    W != 0 does not exclude a vanishing denominator of the chain: for T on a nonuniform grid
    D_k ~ sin(g h_k / 2) sin(g h_{k+1} / 2) sin(g (h_k + h_{k+1}) / 2) vanishes at g (h_k + h_{k+1}) =
    2 pi m although every g h_i < 2 pi; for ET with alpha = 0 at beta h = 2 pi m. Checked on every step.
    """
    with torch.no_grad():
        l, r = x_ext[:-1], x_ext[1:]
        h = r - l
        P, Q = gen.kernels(l, r, h, h, 0)
        dP, dQ = gen.kernels(l, r, h, h, 1)
        a, b = P[:-1] * dQ[1:], dP[:-1] * Q[1:]
        D, S = (a + b).abs(), a.abs() + b.abs()
        rho = D / torch.where(S > 0, S, torch.ones_like(S))
        rho = torch.where(torch.isfinite(a) & torch.isfinite(b), rho, torch.full_like(S, float("nan")))
    return rho.detach().numpy()


def check_wronskian(gen, x_ext: Tensor, strict: bool = True) -> Dict:
    """Check W on [x_ext[0], x_ext[-1]].

    Return {'method', 'sign', 'min_abs', 'max_abs', 'status', 'chain_min'}; status in
    {'ok','warning','error'}. Also check gen.step_check(h_max) for chain degeneracy
    at this step size (Trig: gamma*h = 2*pi*m); damped trigonometric generators also
    check all intervals for local rank loss. The reason is stored in 'step_check'.
    Relative chain denominators are checked on EVERY adjacent pair of steps (`chain_denominators`):
    min rho_k < CHAIN_ERROR (or nan) means 'error'; < CHAIN_WARN means 'warning'.
    With strict and status=='error', raise ValueError.
    """
    lo, hi = float(x_ext[0]), float(x_ext[-1])
    b = gen.wronskian_log_bound(lo, hi)
    if b is not None:
        sign, log_low = b                      # log form: no underflow at large rate*h
        st = "ok" if np.isfinite(log_low) else "error"
        # The log bound is the authoritative diagnostic. A nonzero Wronskian
        # can exceed float64 while the normalized local kernels remain finite.
        lower = 0.0
        if np.isfinite(log_low):
            lower = (math.inf if log_low > math.log(np.finfo(np.float64).max)
                     else math.exp(log_low))
        rep = {"method": "analytic", "sign": sign,
               "min_abs": lower,
               "log_min_abs": log_low, "max_abs": float("nan"), "status": st}
    else:
        g, _ = np.polynomial.legendre.leggauss(16)
        xs = x_ext.detach().numpy()
        pts = [xs]
        for l, r in zip(xs[:-1], xs[1:]):
            pts.append(0.5 * (l + r) + 0.5 * (r - l) * g)
        t = torch.as_tensor(np.sort(np.concatenate(pts)), dtype=torch.float64)
        W = wronskian_values(gen, t).numpy()
        fin = bool(np.all(np.isfinite(W)))
        aw = np.abs(W) if fin else np.array([0.0])
        mx, mn = float(aw.max()), float(aw.min())
        sign_change = fin and bool(np.any(np.sign(W[1:]) != np.sign(W[:-1])))
        st = "ok"
        if (not fin) or sign_change or mn <= 1e-12 * mx or mx == 0.0:
            st = "error"
        elif mn < 1e-8 * mx:
            st = "warning"
        rep = {"method": "numeric", "sign": int(np.sign(W[0])) if fin else 0,
               "min_abs": mn, "max_abs": mx, "status": st,
               "sign_change": sign_change}
    xs = x_ext.detach()
    reason = gen._grid_step_check(xs.diff()) if xs.numel() > 1 else None
    if reason is not None:
        rep["status"] = "error"
        rep["step_check"] = reason
    if gen.order != 2:
        from .generating import Poly
        from .higher import general_chain
        if type(gen) is not Poly and rep["status"] != "error":
            try:
                chain, _ = general_chain(gen, xs[1:-1])
                if not torch.isfinite(torch.linalg.inv(chain)).all():
                    rep["status"] = "error"
            except torch.linalg.LinAlgError:
                rep.update(status="error", chain_check="singular chain")
    elif xs.numel() > 2:
        rho = chain_denominators(gen, xs)
        bad = ~np.isfinite(rho)
        cmin = float(np.min(np.where(bad, 0.0, rho)))
        rep["chain_min"] = cmin
        if bool(bad.any()) or cmin < CHAIN_ERROR:
            k = int(np.argmin(np.where(bad, -1.0, rho)))
            rep["status"] = "error"
            rep["chain_check"] = (f"chain denominator vanishes (rho = {cmin:.3g}) at the steps "
                                  f"{float(xs[k + 1] - xs[k]):.6g}, {float(xs[k + 2] - xs[k + 1]):.6g}: "
                                  "resonance or numerical underflow, the basis cannot be evaluated")
        elif cmin < CHAIN_WARN and rep["status"] == "ok":
            rep["status"] = "warning"
    if rep["status"] == "warning":
        warnings.warn(f"Wronskian nearly degenerate: {rep}", RuntimeWarning)
    if rep["status"] == "error" and strict:
        raise ValueError(f"Wronskian check failed on [{lo:g},{hi:g}]: {rep}")
    return rep
