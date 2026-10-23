"""``edges12`` with the well-conditioned T / H_{p,p} frames (``generating_local``).

Same API as ``grant_bench.edges12``. Only the minimal-spline columns of the families T and H change,
and only by rounding: the basis is mathematically the same (paper M, property (T)). ``edges12`` itself
is left untouched because running jobs import it; new runs use this module or ``use_stable_ms(True)``,
which switches ``edges12`` (and therefore additive12 / modeL12) in the current process only.
Defect: basis error ~eps/(lambda h)^2 at small lambda h, see ``generating_local``.
"""
from __future__ import annotations

import numpy as np
import torch

from minimal_kan.core.generating_local import make_generating_stable
from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis

from . import edges12 as _E
from .edges12 import EdgeSpec, feasible_K, min_K, ms_config, spec, with_K  # noqa: F401  (re-export)

__all__ = ["EdgeSpec", "spec", "with_K", "ms_config", "min_K", "feasible_K", "features", "ms_valid",
           "use_stable_ms", "stable_ms_enabled"]

_ORIG_MS = _E._FEAT["ms"]


def _ms_stable(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    cfg = ms_config(s)
    basis = MinimalSplineBasis(cfg, generating=make_generating_stable(cfg))
    with torch.no_grad():
        F = basis.basis(torch.as_tensor(t, dtype=torch.float64)).numpy()
    return np.ascontiguousarray(F)


def features(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64).ravel()
    F = _ms_stable(s, t) if s.kind == "ms" else _E._FEAT[s.kind](s, t)
    if F.shape != (t.size, s.K):
        raise RuntimeError(f"{s.describe()}: got shape {F.shape}")
    return F


def ms_valid(s: EdgeSpec, n_check: int = 257, tol: float = 1e-8) -> bool:
    try:
        F = features(s, np.linspace(s.a, s.b, n_check))
    except (ValueError, RuntimeError, ZeroDivisionError, FloatingPointError):
        return False
    if not np.all(np.isfinite(F)):
        return False
    return float(np.max(np.abs(F.sum(axis=1) - 1.0))) <= tol


def use_stable_ms(on: bool = True) -> None:
    """Switch ``edges12`` to the stable frames (or back) in THIS process; records the choice."""
    _E._FEAT["ms"] = _ms_stable if on else _ORIG_MS


def stable_ms_enabled() -> bool:
    return _E._FEAT["ms"] is _ms_stable
