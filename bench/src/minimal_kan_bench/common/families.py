"""One factory "family -> generating function" for the suites (AR-6 / CL-11).

Families and their shape parameters (config keys as used by the experiments; library constructor in brackets):

    B   --                          (``Poly()``)
    T   gamma                       (``LocalTrig(gamma)``; frame 'classical': ``Trig(gamma)``)
    H   kappa  (alias p; p = q)     (``LocalHyp(kappa)``; frame 'classical': ``Hyp(kappa, kappa)``)
    EP  l1, l2                      (``ExpRates(l1, l2)``)
    ET  mu, gamma                   (``DampedTrig(mu, gamma)``)

``SHAPE_KEYS`` is the single dictionary of these names; ``SHAPE_ALIASES`` maps the alternative spellings met in
configs and stored records (``p`` for the H rate) to the canonical key, so suites no longer translate
``kappa -> p`` by hand.  The library API is unchanged (its constructors keep their own argument names).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from minimal_kan import basis as MB

__all__ = ["SHAPE_KEYS", "SHAPE_ALIASES", "shape_of", "generating", "generating_scalar"]

SHAPE_KEYS: Dict[str, tuple] = {"B": (), "T": ("gamma",), "H": ("kappa",), "EP": ("l1", "l2"), "ET": ("mu", "gamma")}
SHAPE_ALIASES: Dict[str, Dict[str, str]] = {"H": {"p": "kappa"}}


def shape_of(family: str, params: Mapping[str, Any]) -> Dict[str, float]:
    """Canonical shape dict of ``family`` from ``params`` (aliases resolved, extra keys ignored)."""
    if family not in SHAPE_KEYS:
        raise ValueError(f"unknown family {family!r} ({', '.join(SHAPE_KEYS)})")
    al = SHAPE_ALIASES.get(family, {})
    norm = {al.get(k, k): v for k, v in params.items()}
    missing = [k for k in SHAPE_KEYS[family] if k not in norm]
    if missing:
        raise ValueError(f"family {family}: missing shape parameter(s) {missing} in {dict(params)!r}")
    return {k: float(norm[k]) for k in SHAPE_KEYS[family]}


def generating(family: str, params: Optional[Mapping[str, Any]] = None, frame: str = "local",
               where: str = "") -> MB.GeneratingFunction:
    """Generating function of ``family`` with shape ``params`` (see the module docstring)."""
    if frame not in ("local", "classical"):
        raise ValueError(f"{where or 'generating'}: frame must be 'local' or 'classical', got {frame!r}")
    if family not in SHAPE_KEYS:
        raise ValueError(f"{where + ': ' if where else ''}unknown family {family!r} ({', '.join(SHAPE_KEYS)})")
    s = shape_of(family, params or {})
    if family == "B":
        return MB.Poly()
    if family == "T":
        return MB.LocalTrig(s["gamma"]) if frame == "local" else MB.Trig(s["gamma"])
    if family == "H":
        return MB.LocalHyp(s["kappa"]) if frame == "local" else MB.Hyp(s["kappa"], s["kappa"])
    if family == "EP":
        return MB.ExpRates(s["l1"], s["l2"])
    return MB.DampedTrig(s["mu"], s["gamma"])


def generating_scalar(family: str, value: Optional[float], frame: str = "local",
                      where: str = "") -> MB.GeneratingFunction:
    """One-parameter families B / T / H with the shape as a number (gamma for T, kappa for H)."""
    if family not in ("B", "T", "H"):
        raise ValueError(f"{where + ': ' if where else ''}unknown family {family!r} (B, T, H)")
    key = SHAPE_KEYS[family]
    return generating(family, {key[0]: value} if key else {}, frame=frame, where=where)
