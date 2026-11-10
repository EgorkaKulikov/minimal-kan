"""Проверка вронскиана W = rho' sigma'' - sigma' rho''.

Встроенные семейства -- аналитическая оценка `wronskian_bound`.
Пользовательская порождающая -- численно: 16 узлов Гаусса--Лежандра на
каждом интервале расширенной сетки плюс все узлы. Численная проверка НЕ
доказывает невырожденность (нуль мог попасть между точками).
"""
from __future__ import annotations

import math
import warnings
from typing import Dict

import numpy as np
import torch
from torch import Tensor

__all__ = ["wronskian_values", "check_wronskian"]


def wronskian_values(gen, t: Tensor) -> Tensor:
    with torch.no_grad():
        d1, d2 = gen.phi(t, 1), gen.phi(t, 2)
        return d1[..., 1] * d2[..., 2] - d1[..., 2] * d2[..., 1]


def check_wronskian(gen, x_ext: Tensor, strict: bool = True) -> Dict:
    """Проверить W на [x_ext[0], x_ext[-1]].

    Возврат: {'method', 'sign', 'min_abs', 'max_abs', 'status'}; status in
    {'ok','warning','error'}. Дополнительно gen.step_check(h_max) -- вырожденность
    цепочки при данном шаге (Trig: gamma*h = 2*pi*m); причина -- в 'step_check'.
    При strict и status=='error' -- ValueError.
    """
    lo, hi = float(x_ext[0]), float(x_ext[-1])
    b = gen.wronskian_log_bound(lo, hi)
    if b is not None:
        sign, log_low = b                      # log form: no underflow at large rate*h
        st = "ok" if np.isfinite(log_low) else "error"
        rep = {"method": "analytic", "sign": sign,
               "min_abs": math.exp(log_low) if np.isfinite(log_low) else 0.0,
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
    reason = gen.step_check(float((xs[1:] - xs[:-1]).max())) if xs.numel() > 1 else None
    if reason is not None:
        rep["status"] = "error"
        rep["step_check"] = reason
    if rep["status"] == "warning":
        warnings.warn(f"Wronskian nearly degenerate: {rep}", RuntimeWarning)
    if rep["status"] == "error" and strict:
        raise ValueError(f"Wronskian check failed on [{lo:g},{hi:g}]: {rep}")
    return rep
