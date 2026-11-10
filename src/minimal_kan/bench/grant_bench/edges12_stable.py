"""``edges12`` with the well-conditioned T / H_{p,p} frames (``generating_local``).

Since 2026-11-10 these frames are the default of ``core.make_generating``, so ``edges12`` itself already
uses them and no process-wide switch is needed. ``use_stable_ms`` / ``stable_ms_enabled`` keep their
signatures for the T-ML-12 driver: ``use_stable_ms(True)`` is a no-op, ``use_stable_ms(False)`` warns and
changes nothing (the classical frames are reachable only explicitly, ``make_generating(cfg, stable=False)``).
Defect of the classical frames: basis error ~eps/(lambda h)^2 at small lambda h, see ``generating_local``.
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
    """Compatibility shim: the stable frames are the default of ``core.make_generating``.

    ``on=True`` does nothing; ``on=False`` warns and does nothing: switching every minimal-spline edge of
    the process back to the classical frames is exactly the hidden global state this module used to have.
    """
    if not on:
        import warnings
        warnings.warn("use_stable_ms(False) has no effect: the stable frames are the default; build the "
                      "classical frames explicitly with make_generating(cfg, stable=False)",
                      DeprecationWarning, stacklevel=2)


def stable_ms_enabled() -> bool:
    """Always True: ``edges12`` builds its minimal-spline bases with ``make_generating`` (stable)."""
    return True
