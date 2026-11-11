"""CalendarKAN: one-layer minimal-spline KAN for long-term forecasting with calendar edges (T-ML-11).

Port of the former ``src/minimal_kan/bench/calendar_kan.py`` (on ``core.kan_layer``) to
``minimal_kan.nn.KANLayer``; the model, its arms and its initialisation are unchanged.

Channel-independent: every channel of the multivariate series is forecast by the same layer from its own
96 lags plus the calendar features of the FIRST forecast step only (no history marks).

Arms (P(A) == P(B) exactly; C and D are input ablations):
  A  calendar on T-edges for HourOfDay / DayOfWeek (gamma from the period), other calendar features
     on B-edges;
  B  the same calendar, all on B-edges;
  C  no calendar;
  D  HourOfDay / DayOfWeek as linear features (1, sin g*tau, cos g*tau), other calendar features on
     B-edges.

Correspondence with the former layer (docs/migration/nn.md): ``MinimalSplineKANLayer(n_in, n_out, cfg,
use_base)`` -> ``KANLayer(n_in, n_out, edges, base='silu' if use_base, base_clamp=True, base_init='xavier',
init=InitConfig('coef', 0.1, layout='edge'))``; the random draws (coefficients N(0, 0.1^2) on the
(n_out, n_in, n+2) grid, then Xavier-uniform w) are taken in the same order and shape, so the initial
weights equal the former ones for a given seed.  T-edges use ``LocalTrig`` (the stable local frame; the
former run used the classical T frame of core, see MIGRATION.md).
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.basis import LocalTrig, Poly
from minimal_kan.nn import EdgeSpec, InitConfig, KANLayer

__all__ = ["CalendarKAN", "calendar_names", "first_step_marks", "GAMMA_HOUR", "GAMMA_DOW", "PERIODIC",
           "ARMS"]

# TSLib time features: HourOfDay = hour/23 - 0.5, DayOfWeek = dow/6 - 0.5.
# A period of 24 h is 24/23 in feature units, a period of 7 d is 7/6.
GAMMA_HOUR = 2.0 * math.pi * 23.0 / 24.0
GAMMA_DOW = 2.0 * math.pi * 6.0 / 7.0
PERIODIC = {"HourOfDay": GAMMA_HOUR, "DayOfWeek": GAMMA_DOW}
ARMS = ("A", "B", "C", "D")


def calendar_names(freq: str) -> List[str]:
    """Column order of TSLib `time_features` for the given freq ('h' or 't')."""
    f = freq.lower()
    if f == "h":
        return ["HourOfDay", "DayOfWeek", "DayOfMonth", "DayOfYear"]
    if f in ("t", "15min", "min"):
        return ["MinuteOfHour", "HourOfDay", "DayOfWeek", "DayOfMonth", "DayOfYear"]
    raise ValueError(f"unsupported freq {freq!r} for T-ML-11")


def first_step_marks(x_mark_dec: Tensor, label_len: int) -> Tensor:
    """Calendar marks of the first forecast step t0 + 1 (decoder marks: label_len known steps first)."""
    return x_mark_dec[:, label_len, :]


def _layer(n_in: int, n_out: int, edges, use_base: bool = False) -> KANLayer:
    """The former ``MinimalSplineKANLayer(n_in, n_out, cfg, use_base)`` with its default init."""
    return KANLayer(n_in, n_out, edges, base="silu" if use_base else None, base_clamp=True,
                    base_init="xavier", init=InitConfig(scheme="coef", sigma=0.1, layout="edge"))


def _cal_edges(names: List[str], arm: str, n: int) -> List[EdgeSpec]:
    """Edges of the calendar block for arms A and B (one B generating object shared by the B-edges)."""
    poly = Poly()
    out = []
    for nm in names:
        if arm == "A" and nm in PERIODIC:
            out.append(EdgeSpec(LocalTrig(PERIODIC[nm]), n=n, a=-0.5, b=0.5))
        else:
            out.append(EdgeSpec(poly, n=n, a=-0.5, b=0.5))
    return out


class CalendarKAN(nn.Module):
    """y_hat[c, h] = sum_l g_{h,l}(x_c[l]) + sum_k g_{h,k}(tau_k)  (L = 1).

    Arguments
      seq_len, pred_len   : window and horizon (TSLib);
      freq                : 'h' (ETTh) or 't' (ETTm), defines the calendar columns;
      arm                 : 'A' | 'B' | 'C' | 'D' (see module docstring);
      lag_n, lag_a, lag_b : B-edges of the lags (n intervals on [a, b]);
      cal_n               : intervals of the calendar edges on [-0.5, 0.5];
      label_len           : TSLib label_len (index of the first forecast mark).
    Computation is in float64; the output is cast back to the input dtype.
    """

    def __init__(self, seq_len: int, pred_len: int, freq: str, arm: str, label_len: int, lag_n: int = 10,
                 lag_a: float = -6.0, lag_b: float = 6.0, cal_n: int = 5):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        self.seq_len, self.pred_len = int(seq_len), int(pred_len)
        self.label_len = int(label_len)
        self.arm = arm
        self.names = calendar_names(freq)
        # Lag edges: B, residual SiLU (w^r), common to all arms.
        self.lag = _layer(self.seq_len, self.pred_len, EdgeSpec(Poly(), n=lag_n, a=lag_a, b=lag_b),
                          use_base=True)
        self.cal = None
        self.lin = None
        self.periodic_idx: List[int] = []
        if arm in ("A", "B"):
            self.cal = _layer(len(self.names), self.pred_len, _cal_edges(self.names, arm, cal_n))
            self.cal_idx = list(range(len(self.names)))
        elif arm == "D":
            self.periodic_idx = [i for i, nm in enumerate(self.names) if nm in PERIODIC]
            rest = [i for i, nm in enumerate(self.names) if nm not in PERIODIC]
            self.cal_idx = rest
            self.cal = _layer(len(rest), self.pred_len, EdgeSpec(Poly(), n=cal_n, a=-0.5, b=0.5))
            gam = torch.tensor([PERIODIC[self.names[i]] for i in self.periodic_idx], dtype=torch.float64)
            self.register_buffer("gammas", gam)
            self.lin = nn.Linear(2 * len(self.periodic_idx), self.pred_len, dtype=torch.float64)
        else:
            self.cal_idx = []

    def forward(self, x_enc: Tensor, x_mark_enc: Optional[Tensor] = None, x_dec: Optional[Tensor] = None,
                x_mark_dec: Optional[Tensor] = None, mask=None) -> Tensor:
        dt = x_enc.dtype
        B, L, C = x_enc.shape
        z = x_enc.permute(0, 2, 1).reshape(B * C, L).to(torch.float64)
        y = self.lag(z)                                   # (B*C, H)
        if self.arm != "C":
            tau = first_step_marks(x_mark_dec, self.label_len).to(torch.float64)   # (B, k)
            out_c = torch.zeros(B, self.pred_len, dtype=torch.float64, device=y.device)
            if self.cal is not None and len(self.cal_idx) > 0:
                out_c = out_c + self.cal(tau[:, self.cal_idx])
            if self.lin is not None:
                ph = tau[:, self.periodic_idx] * self.gammas
                out_c = out_c + self.lin(torch.cat([torch.sin(ph), torch.cos(ph)], dim=-1))
            y = y + out_c.repeat_interleave(C, dim=0)
        return y.reshape(B, C, self.pred_len).permute(0, 2, 1).to(dt)
