"""Edge feature maps for protocol T-ML-12 (parameter efficiency), linear in coefficients.

An edge is a function of one variable g(t) = sum_k c_k e_k(t) on [a, b]. This module builds the
design columns e_k(t) (float64, numpy) for the edge kinds compared in T-ML-12:

  'ms'      quadratic minimal splines (families B, T, H = H_{p,p}, EP, ET; ``BasisConfig``),
            K = n + 2 columns, n >= 3 grid intervals;
  'bspl'    polynomial B-splines of degree k (default 3, as in pykan / efficient-kan), uniform
            knots extended by k on each side, K = G + k columns, G >= 1 intervals;
  'fourier' 1, cos(j w0 (t-a)), sin(j w0 (t-a)), j = 1..J, K = 2J + 1, w0 = 2 pi / period,
            period = 2 (b - a) by default (no forced periodicity on [a, b]);
  'cheb'    Chebyshev polynomials T_0..T_deg of s = (2t - a - b)/(b - a), K = deg + 1;
  'rbf'     Gaussians exp(-((t - c_i)/w)^2), m centres equispaced on [a, b],
            w = width_ratio (b - a)/(m - 1), K = m (no constant column; the additive model
            carries one global intercept).

``EdgeSpec`` fixes kind, number of columns K and shape parameters; ``features`` evaluates it;
``feasible_K`` maps a column budget to the largest admissible K.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis

KINDS = ("ms", "bspl", "fourier", "cheb", "rbf")
MS_FAMILIES = ("B", "T", "H", "EP", "ET")


def _shape(d: Dict[str, object]) -> Tuple[Tuple[str, object], ...]:
    return tuple(sorted(d.items()))


def min_K(kind: str, bspl_degree: int = 3) -> int:
    return {"ms": 5, "bspl": bspl_degree + 1, "fourier": 3, "cheb": 2, "rbf": 2}[kind]


def feasible_K(kind: str, K_max: int, bspl_degree: int = 3) -> Optional[int]:
    """Largest admissible number of columns <= K_max for this kind (None if there is none)."""
    if K_max < min_K(kind, bspl_degree):
        return None
    if kind == "fourier":
        return K_max if K_max % 2 == 1 else K_max - 1
    return int(K_max)


@dataclass(frozen=True)
class EdgeSpec:
    """One edge: kind, number of columns K, interval [a, b] and shape parameters.

    shape (sorted tuple of pairs): kind 'ms' -> {'family': 'T', 'gamma': 3.0} etc.;
    'bspl' -> {'k': 3}; 'fourier' -> {'period': ...}; 'rbf' -> {'width_ratio': ...}.
    """

    kind: str
    K: int
    a: float = -1.0
    b: float = 1.0
    shape: Tuple[Tuple[str, object], ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        deg = int(dict(self.shape).get("k", 3))
        if feasible_K(self.kind, self.K, deg) != self.K:
            raise ValueError(f"K={self.K} is not admissible for kind {self.kind!r}")

    @property
    def params(self) -> Dict[str, object]:
        return dict(self.shape)

    def describe(self) -> str:
        p = ",".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.shape)
        return f"{self.kind}[K={self.K}" + (f",{p}" if p else "") + "]"


def spec(kind: str, K: int, a: float = -1.0, b: float = 1.0, **shape) -> EdgeSpec:
    return EdgeSpec(kind=kind, K=int(K), a=a, b=b, shape=_shape(shape))


def with_K(s: EdgeSpec, K: int) -> EdgeSpec:
    return replace(s, K=int(K))


def ms_config(s: EdgeSpec) -> BasisConfig:
    """BasisConfig of a minimal-spline edge (H means H_{p,p}: shift-invariant, shift=True)."""
    p = s.params
    fam = p["family"]
    kw = dict(family=fam, n=s.K - 2, a=s.a, b=s.b)
    if fam == "T":
        kw["gamma"] = float(p["gamma"])
    elif fam == "H":
        kw["p"] = kw["q"] = float(p["p"])
    elif fam == "EP":
        kw["l1"], kw["l2"] = float(p["l1"]), float(p["l2"])
    elif fam == "ET":
        kw["mu"], kw["gamma"] = float(p["mu"]), float(p["gamma"])
    return BasisConfig(**kw)


def _ms(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    basis = MinimalSplineBasis(ms_config(s))
    with torch.no_grad():
        F = basis.basis(torch.as_tensor(t, dtype=torch.float64)).numpy()
    return np.ascontiguousarray(F)


def _bspl(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    from scipy.interpolate import BSpline
    k = int(s.params.get("k", 3))
    G = s.K - k
    h = (s.b - s.a) / G
    # r10 (finding N2 of plan-critique-protocols-9): the interior knots are np.linspace(a, b, G + 1),
    # so the end knots are exactly a and b; s.a + h * arange(...) gave b - 2e-16 and t = b raised
    # ValueError at some K (e.g. 512, 768). Points are clipped to [a, b].
    inner = np.linspace(s.a, s.b, G + 1)
    knots = np.concatenate([s.a - h * np.arange(k, 0, -1), inner, s.b + h * np.arange(1, k + 1)])
    return BSpline.design_matrix(np.clip(t, s.a, s.b), knots, k).toarray()


def _fourier(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    J = (s.K - 1) // 2
    period = float(s.params.get("period", 2.0 * (s.b - s.a)))
    u = (t - s.a)[:, None] * ((2.0 * np.pi / period) * np.arange(1, J + 1))[None, :]
    return np.hstack([np.ones((t.size, 1)), np.cos(u), np.sin(u)])


def _cheb(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    x = (2.0 * t - s.a - s.b) / (s.b - s.a)
    T = [np.ones_like(x), x]
    for _ in range(2, s.K):
        T.append(2.0 * x * T[-1] - T[-2])
    return np.stack(T[: s.K], axis=1)


def _rbf(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    c = np.linspace(s.a, s.b, s.K)
    w = float(s.params.get("width_ratio", 1.0)) * (s.b - s.a) / (s.K - 1)
    r = (t[:, None] - c[None, :]) / w
    return np.exp(-r * r)


_FEAT = {"ms": _ms, "bspl": _bspl, "fourier": _fourier, "cheb": _cheb, "rbf": _rbf}


def features(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    """Design columns (T, K) of the edge at points t (1-D, inside [a, b]); float64."""
    t = np.asarray(t, dtype=np.float64).ravel()
    F = _FEAT[s.kind](s, t)
    if F.shape != (t.size, s.K):
        raise RuntimeError(f"{s.describe()}: got shape {F.shape}")
    return F


def ms_valid(s: EdgeSpec, n_check: int = 257, tol: float = 1e-8) -> bool:
    """Gate for a minimal-spline edge: finite values and partition of unity on [a, b]."""
    try:
        F = features(s, np.linspace(s.a, s.b, n_check))
    except (ValueError, RuntimeError, ZeroDivisionError, FloatingPointError):
        return False
    if not np.all(np.isfinite(F)):
        return False
    return float(np.max(np.abs(F.sum(axis=1) - 1.0))) <= tol
