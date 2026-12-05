"""Targets of E8 (former ``experiments/paper-ml/common/common_e810.make_target``).

A target is a function of u in [-1, 1] divided by its sup on ``linspace(-1, 1, 20001)`` (former ``_normalize``;
division as before, for bitwise equality).  ``shape`` is the parameter in u (no GAMMA_X / 2 conversion).
Registered names carry the prefix ``e8:`` followed by the former name (``sin(2)``, ``two_freq(4)``, ``runge``).
The design lists of the former script (cases of Q1, Q2 / practicality and the failure modes) live here too.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
from torch import Tensor

A, B = -1.0, 1.0
F64 = torch.float64

# former run_e8_shape.py: Q1 cases (:162), Q2 and practicality cases (:196, :230), failure modes (:292)
Q1_CASES = ([("sin", g, "T") for g in (2.0, 3.0, 4.0, 5.0, 6.0)] + [("trig_full", 4.0, "T")]
            + [("sinh", k, "H") for k in (1.5, 2.0, 3.0)] + [("hyp_full", 3.0, "H")])
Q2_CASES = [("sin", 4.0, "T"), ("sin", 2.0, "T"), ("sin", 6.0, "T"), ("trig_full", 4.0, "T"),
            ("sinh", 3.0, "H"), ("sinh", 1.5, "H")]
FAIL_CASES = [("two_freq", 4.0, "T"), ("mixed", None, "T"), ("runge", None, "T"), ("mixed", None, "H"),
              ("runge", None, "H"), ("poly", None, "T")]
KINK_NAME = "\u0438\u0437\u043b\u043e\u043c |u-0.2|"            # former run_e810_fixups.py:161 (part C)


def _raw(kind: str, g: Optional[float]) -> Callable[[Tensor], Tensor]:
    if kind == "sin":
        return lambda u: torch.sin(g * u)
    if kind == "trig_full":
        return lambda u: 0.7 * torch.sin(g * u) + 0.4 * torch.cos(g * u) + 0.2
    if kind == "sinh":
        return lambda u: torch.sinh(g * u)
    if kind == "hyp_full":
        return lambda u: 0.6 * torch.sinh(g * u) + 0.5 * torch.cosh(g * u) - 0.3
    if kind == "poly":
        return lambda u: 1.0 + 0.5 * u - 0.8 * u * u
    if kind == "two_freq":
        g0 = float(g if g is not None else 4.0)
        return lambda u: torch.sin(g0 * u) + 0.6 * torch.sin(2.7 * g0 * u)
    if kind == "mixed":
        return lambda u: 0.4 * u * u + torch.sin(4.0 * u) + 0.3 * torch.sinh(3.0 * u)
    if kind == "runge":
        return lambda u: 1.0 / (1.0 + 25.0 * u * u)
    if kind == "kink":
        return lambda u: (u - 0.2).abs()
    raise ValueError(f"training_e (E8): unknown target kind {kind!r}")


FAMILY = {"sin": "T", "trig_full": "T", "sinh": "H", "hyp_full": "H", "poly": "B"}


class E8Target:
    """Normalised target f(u) / sup|f| on [-1, 1]; ``true_shape`` is None without a true shape parameter."""

    d = 1

    def __init__(self, kind: str, shape: Optional[float] = None, name: Optional[str] = None):
        raw = _raw(kind, shape)
        self.scale = float(raw(torch.linspace(A, B, 20001, dtype=F64)).abs().max())
        if not self.scale > 0:
            raise ValueError("zero amplitude")
        self._raw = raw
        self.kind, self.family = kind, FAMILY.get(kind)
        self.true_shape = shape if kind in ("sin", "trig_full", "sinh", "hyp_full") else None
        self.name = name or (kind if shape is None else f"{kind}({shape:g})")
        self.formula = self.name

    def __call__(self, u: Tensor) -> Tensor:
        return self._raw(u) / self.scale

    def edge(self, u: Tensor) -> Tensor:
        return self(u)


class _NoData:
    """Placeholder target of cells without data (gradient-path check, reparametrisation decay, E10 rows)."""

    d = 1

    def __init__(self, name: str, formula: str):
        self.name, self.formula = name, formula


def make_targets() -> Dict[str, object]:
    out: Dict[str, object] = {}
    for kind, sh, _ in Q1_CASES + Q2_CASES + FAIL_CASES:
        t = E8Target(kind, sh)
        out[f"e8:{t.name}"] = t
    out["e8:kink"] = E8Target("kink", None, KINK_NAME)
    out["e8:none"] = _NoData("none", "no data: functional of the basis / of the reparametrisation")
    for d in (2, 4):
        out[f"e8:add{d}d_harm"] = _NoData(f"add{d}d_harm", f"E10 additive harmonic target, d = {d} "
                                          "(stored rows only)")
    return out
