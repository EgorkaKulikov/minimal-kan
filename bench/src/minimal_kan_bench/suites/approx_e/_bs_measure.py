"""Stability indicators of one minimal-spline basis on [-1, 1] (former E15: ``run_e15_stability.measure``,
``repro_local``, ``measure_bspline``), computed on the library ``minimal_kan.basis``.

Families: B (``Poly``), T (``LocalTrig(gamma)``), H (``LocalHyp(kappa)``), gamma*h = kappa*h = shape scale; the
shift block uses ``Hyp(kappa, kappa)`` (local frame) against the global frame (1, sinh kt, cosh kt)
(``Custom``, shift_invariant False); p != q: ``Hyp(p, q)`` (global frame, the space is not shift-invariant) against
the same functions declared shift-invariant (the substituted basis).  Thresholds: former ``GateThresholds``
(partition of unity, reproduction, C^1 jump 1e-11; support 1e-12; 40 n check points).  Indicators:
  pou_err, repro_err (reproduction of phi by the chain columns, local frame, as the former ``repro_local``),
  c1_jump (exact one-sided values and derivatives at the inner nodes), gram_cond (8-point Gauss-Legendre per
  interval), design_cond (40 n points), min_val, den_min / chain_min (normalised d_k.a_k and det[a_{k-2},
  a_{k-1}, a_k] of the chain columns -- frame-dependent diagnostics, not criteria), ok / limiting.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch import Tensor

from minimal_kan import basis as MB
from minimal_kan.baselines import BSplineBasis

F64 = torch.float64
A_LEFT, B_RIGHT = -1.0, 1.0
POU, SUPPORT, REPRO, C1 = 1e-11, 1e-12, 1e-11, 1e-11
DENSE = 40
_NAN = float("nan")


def dense_grid(n: int, per: int = DENSE) -> Tensor:
    return torch.linspace(A_LEFT, B_RIGHT, per * n + 1, dtype=F64)[:-1]


def gauss_grid(n: int, npt: int = 8) -> Tuple[Tensor, Tensor]:
    gx, gw = np.polynomial.legendre.leggauss(npt)
    gx, gw = torch.from_numpy(gx).to(F64), torch.from_numpy(gw).to(F64)
    h = (B_RIGHT - A_LEFT) / n
    xs, ws = [], []
    for k in range(n):
        lo = A_LEFT + k * h
        hi = lo + h
        xs.append(0.5 * (hi - lo) * gx + 0.5 * (hi + lo))
        ws.append(0.5 * (hi - lo) * gw)
    return torch.cat(xs), torch.cat(ws)


def design_cond(mat: Tensor) -> float:
    if not torch.isfinite(mat).all():
        return _NAN
    try:
        s = torch.linalg.svdvals(mat.to(F64))
        smin = float(s.min())
        return float("inf") if smin <= 0.0 else float(s.max()) / smin
    except (RuntimeError, ValueError):  # linalg failure -> cond = inf (diagnostic only)
        return float("inf")


def gram_cond_from(mat: Tensor, w: Tensor) -> float:
    G = (mat * w[:, None]).T @ mat
    try:
        return float(torch.linalg.cond(G))
    except (RuntimeError, ValueError):  # linalg failure -> cond = inf (diagnostic only)
        return float("inf")


def hyp_frame(p: float, q: float, invariant: bool) -> MB.GeneratingFunction:
    """(1, sinh pt, cosh qt) as a user frame: invariant=False -> global coordinates, True -> local ones."""
    return MB.Custom(lambda t: torch.sinh(p * t), lambda t: p * torch.cosh(p * t), lambda t: p * p * torch.sinh(p * t),
                     lambda t: torch.cosh(q * t), lambda t: q * torch.sinh(q * t), lambda t: q * q * torch.cosh(q * t),
                     shift_invariant=invariant)


def generating(family: str, n: int, scale: float, frame: str = "local") -> MB.GeneratingFunction:
    """frame 'local': LocalTrig / LocalHyp (library default, well conditioned at small scale); 'classical':
    Trig(gamma) = (1, sin gt, cos gt) / Hyp(k, k) = (1, sinh kt, cosh kt) -- the frames of the former core."""
    h = (B_RIGHT - A_LEFT) / n
    if frame not in ("local", "classical"):
        raise ValueError(f"basis-stability: frame must be 'local' or 'classical', got {frame!r}")
    if family == "B":
        return MB.Poly()
    if family == "T":
        return MB.LocalTrig(scale / h) if frame == "local" else MB.Trig(scale / h)
    if family == "H":
        return MB.LocalHyp(scale / h) if frame == "local" else MB.Hyp(scale / h, scale / h)
    raise ValueError(f"basis-stability: unknown family {family!r}")


def make_basis(gen: MB.GeneratingFunction, n: int) -> MB.MinimalSplineBasis:
    return MB.MinimalSplineBasis.uniform(n, A_LEFT, B_RIGHT, gen, check=False)


def _unit(v: Tensor) -> Tensor:
    return v.norm(dim=-1).clamp_min(1e-300)


def indicators(b: MB.MinimalSplineBasis, c1_tol: float = C1) -> Dict[str, Any]:
    """All indicators of one basis (see the module docstring); never raises."""
    r: Dict[str, Any] = {}
    n, gen = b.n, b.gen
    try:
        with torch.no_grad():
            td = dense_grid(n)
            W = b.dense(td)
            if not bool(torch.isfinite(W).all()):
                raise FloatingPointError("non-finite basis values")
            r["pou_err"] = float((W.sum(-1) - 1.0).abs().max())
            r["min_val"] = float(W.min())
            r["design_cond"] = design_cond(W)
            tq, wq = gauss_grid(n)
            r["gram_cond"] = gram_cond_from(b.dense(tq), wq)
            # reproduction of phi in the frame of the chain columns (local for shift-invariant spaces)
            A, c = b.chain_columns()
            k = b.interval_index(td)
            _, vals = b.eval_sparse(td)
            want = gen.phi(td - c[k], 0)
            got = (vals.unsqueeze(-1) * A[k]).sum(-2)
            an = float(A.abs().max())
            rep = 0.0
            for i in range(3):
                sc = max(1.0, float(want[:, i].abs().max()), an)
                rep = max(rep, float((got[:, i] - want[:, i]).abs().max()) / sc)
            r["repro_err"] = rep if math.isfinite(an) and rep == rep else _NAN
            # diagnostics of the chain: d_k = phi x phi' at x_k (frame of c), a_{k-2}, a_{k-1}, a_k
            xk = b.x[:n] - c
            d0 = torch.cross(gen.phi(xk, 0), gen.phi(xk, 1), dim=-1)
            ak = A[:, 2]
            r["den_min"] = float(((d0 * ak).sum(-1).abs() / (_unit(d0) * _unit(ak))).min())
            nrm = _unit(A[:, 0]) * _unit(A[:, 1]) * _unit(A[:, 2])
            r["chain_min"] = float((torch.linalg.det(A.transpose(-1, -2)).abs() / nrm).min())
            # C^1 jump at the inner nodes: exact one-sided values (intervals k and k - 1)
            c1 = 0.0
            if n >= 2:
                kk = torch.arange(1, n)
                xn = b.x[1:n]
                for dv in (0, 1):
                    wr = b.scatter(kk, b.eval_on(xn, kk, dv))
                    wl = b.scatter(kk - 1, b.eval_on(xn, kk - 1, dv))
                    sc = torch.maximum(torch.ones_like(wr), torch.maximum(wr.abs(), wl.abs()))
                    c1 = max(c1, float(((wr - wl).abs() / sc).max()))
            r["c1_jump"] = c1
            # support: omega_k at x_k (right limit) and omega_{k-2} at x_{k+1} (left limit)
            kk = torch.arange(n)
            r["support_err"] = max(float(b.eval_on(b.x[:n], kk, 0)[:, 2].abs().max()),
                                   float(b.eval_on(b.x[1:], kk, 0)[:, 0].abs().max()))
    except (FloatingPointError, ValueError, RuntimeError, ZeroDivisionError) as exc:
        r["error"] = f"{type(exc).__name__}: {exc}"
    for key in ("pou_err", "repro_err", "c1_jump", "support_err", "gram_cond", "design_cond", "min_val",
                "den_min", "chain_min"):
        r.setdefault(key, _NAN)
    lim = [nm for nm, v, tol in (("ПЕ", r["pou_err"], POU), ("воспр", r["repro_err"], REPRO),
                                 ("C1", r["c1_jump"], c1_tol), ("носитель", r["support_err"], SUPPORT))
           if not (v == v and v <= tol)]
    r["limiting"] = ",".join(lim)
    r["ok"] = float(not lim)
    return r


def measure(family: str, n: int, scale: float = 0.4, c1_tol: float = C1, frame: str = "local") -> Dict[str, Any]:
    """Indicators of the family at the dimensionless shape parameter ``scale`` (gamma*h = kappa*h)."""
    try:
        b = make_basis(generating(family, n, scale, frame), n)
    except (FloatingPointError, ValueError, RuntimeError, ZeroDivisionError) as exc:
        return indicators_failed(f"{type(exc).__name__}: {exc}")
    return indicators(b, c1_tol)


def indicators_failed(msg: str) -> Dict[str, Any]:
    r: Dict[str, Any] = {k: _NAN for k in ("pou_err", "repro_err", "c1_jump", "support_err", "gram_cond",
                                            "design_cond", "min_val", "den_min", "chain_min")}
    r.update(error=msg, limiting="построение", ok=0.0)
    return r


def measure_bspline(n: int, order: int) -> Dict[str, Any]:
    """Classical B-splines of order k (Cox--de Boor, ``minimal_kan.baselines.BSplineBasis``): pou, min,
    conditioning and the reproduction of t by the Greville coefficients (former ``measure_bspline``)."""
    bs = BSplineBasis(n, order, A_LEFT, B_RIGHT)
    with torch.no_grad():
        td = dense_grid(n)
        W = bs(td)
        tq, wq = gauss_grid(n)
        g = bs.grid
        grev = torch.stack([g[i + 1:i + order + 1].mean() for i in range(bs.n_basis)])
        return {"pou_err": float((W.sum(-1) - 1.0).abs().max()), "min_val": float(W.min()),
                "design_cond": design_cond(W), "gram_cond": gram_cond_from(bs(tq), wq),
                "repro_err": float((W @ grev - td).abs().max()), "ok": 1.0}
