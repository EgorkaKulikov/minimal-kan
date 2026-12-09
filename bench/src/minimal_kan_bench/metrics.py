"""Metrics: ``metric(model, data) -> float`` (data: dict x_tr, y_tr[, x_val, y_val][, x_te, y_te])."""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor

from .registry import register

__all__ = ["predict", "rmse", "max_abs"]


def predict(model: torch.nn.Module, x: Tensor, like: Tensor) -> Tensor:
    """Align scalar outputs (N,) / (N, 1); reject every other shape mismatch."""
    out = model(x)
    if out.dim() == like.dim() + 1 and out.shape[-1] == 1:
        out = out.squeeze(-1)
    elif out.ndim == 1 and like.ndim == 2 and like.shape[-1] == 1:
        out = out.unsqueeze(-1)
    if out.shape != like.shape:
        raise ValueError(f"prediction shape {tuple(out.shape)} does not match target shape {tuple(like.shape)}")
    return out


def rmse(model: torch.nn.Module, x: Tensor, y: Tensor) -> float:
    with torch.no_grad():
        return float(torch.sqrt(((predict(model, x, y) - y) ** 2).mean()))


def max_abs(model: torch.nn.Module, x: Tensor, y: Tensor) -> float:
    with torch.no_grad():
        return float((predict(model, x, y) - y).abs().max())


def _split(data: Dict[str, Tensor], s: str):
    if f"x_{s}" not in data:
        return None
    return data[f"x_{s}"], data[f"y_{s}"]


def _make(split: str, fn):
    def metric(model, data):
        xy = _split(data, split)
        return float("nan") if xy is None else fn(model, *xy)
    return metric


for _s, _label in (("tr", "train"), ("val", "val"), ("te", "test")):
    register("metric", f"rmse_{_label}", doc=f"RMSE on the {_label} split")(_make(_s, rmse))
    register("metric", f"maxerr_{_label}", doc=f"max |error| on the {_label} split")(_make(_s, max_abs))


@register("metric", "n_params", doc="number of trainable parameters")
def n_params(model, data) -> float:
    return float(sum(p.numel() for p in model.parameters() if p.requires_grad))
