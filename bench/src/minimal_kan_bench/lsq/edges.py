"""Edge feature maps of the least-squares parameter sweep, on the library (``minimal_kan``).

An edge is a function of one variable g(t) = sum_k c_k e_k(t) on [a, b]; ``features`` returns the
design columns e_k(t) (float64 numpy) for the edge kinds of protocol T-ML-12:

  'ms'      quadratic minimal splines (``minimal_kan.basis``; families B, T (LocalTrig), H = H_{p,p}
            (LocalHyp), EP (ExpRates), ET (DampedTrig)), K = n + 2 columns, n >= 3 intervals;
  'bspl'    polynomial B-splines of degree k (default 3), uniform knots extended by k on each side,
            K = G + k columns (scipy design matrix, points clipped to [a, b]);
  'fourier' 1, cos(j w0 (t-a)), sin(j w0 (t-a)), j = 1..J, K = 2J + 1, w0 = 2 pi / period
            (``minimal_kan.baselines.FourierBasis`` on t - a);
  'cheb'    T_0..T_deg of s = (2t - a - b)/(b - a), K = deg + 1 (``minimal_kan.baselines.ChebyshevBasis``);
  'rbf'     exp(-((t - c_i)/w)^2), m centres equispaced on [a, b], w = width_ratio (b - a)/(m - 1), K = m
            (``minimal_kan.baselines.GaussianRBFBasis``; no constant column).

Former module: ``minimal_kan.bench.grant_bench.edges12`` / ``edges12_stable`` (core basis by the chain
formulas). The minimal-spline columns here come from ``minimal_kan.basis`` (kernel formulas); the two
agree to rounding (tests/bench_pkg/test_param_efficiency.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from minimal_kan import basis as MB
from minimal_kan.baselines import ChebyshevBasis, FourierBasis, GaussianRBFBasis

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
    """One edge: kind, number of columns K, interval [a, b] and shape parameters (sorted pairs)."""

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


def generating(s: EdgeSpec) -> MB.GeneratingFunction:
    """Generating space of a minimal-spline edge (H means H_{p,p}; T and H in the stable local frames)."""
    p = s.params
    fam = p["family"]
    if fam == "B":
        return MB.Poly()
    if fam == "T":
        return MB.LocalTrig(float(p["gamma"]))
    if fam == "H":
        return MB.LocalHyp(float(p["p"]))
    if fam == "EP":
        return MB.ExpRates(float(p["l1"]), float(p["l2"]))
    if fam == "ET":
        return MB.DampedTrig(float(p["mu"]), float(p["gamma"]))
    raise ValueError(f"unknown minimal-spline family {fam!r}")


def _ms(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    basis = MB.MinimalSplineBasis.uniform(s.K - 2, s.a, s.b, generating(s))
    with torch.no_grad():
        F = basis.dense(torch.as_tensor(t, dtype=torch.float64)).numpy()
    return np.ascontiguousarray(F)


def _bspl(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    from scipy.interpolate import BSpline
    k = int(s.params.get("k", 3))
    G = s.K - k
    h = (s.b - s.a) / G
    # interior knots by linspace, so the end knots are exactly a and b (t = b is inside); points clipped
    inner = np.linspace(s.a, s.b, G + 1)
    knots = np.concatenate([s.a - h * np.arange(k, 0, -1), inner, s.b + h * np.arange(1, k + 1)])
    return BSpline.design_matrix(np.clip(t, s.a, s.b), knots, k).toarray()


def _fourier(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    J = (s.K - 1) // 2
    period = float(s.params.get("period", 2.0 * (s.b - s.a)))
    fb = FourierBasis(J, s.a, s.b, omega=2.0 * math.pi / period, constant=True, order="cos_sin",
                      input_map="identity")
    with torch.no_grad():
        return fb.eval(torch.as_tensor(t - s.a, dtype=torch.float64)).numpy()


def _cheb(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    cb = ChebyshevBasis(s.K - 1, s.a, s.b, input_map="affine")
    with torch.no_grad():
        return cb.eval(torch.as_tensor(t, dtype=torch.float64)).numpy()


def _rbf(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    rb = GaussianRBFBasis(s.K, s.a, s.b, width_ratio=float(s.params.get("width_ratio", 1.0)))
    with torch.no_grad():
        return rb.eval(torch.as_tensor(t, dtype=torch.float64)).numpy()


_FEAT = {"ms": _ms, "bspl": _bspl, "fourier": _fourier, "cheb": _cheb, "rbf": _rbf}


def features(s: EdgeSpec, t: np.ndarray) -> np.ndarray:
    """Design columns (T, K) of the edge at points t (1-D, inside [a, b]); float64."""
    t = np.asarray(t, dtype=np.float64).ravel()
    F = _FEAT[s.kind](s, t)
    if F.shape != (t.size, s.K):
        raise RuntimeError(f"{s.describe()}: got shape {F.shape}")
    return F


def ms_valid(s: EdgeSpec, n_check: int = 257, tol: float = 1e-8) -> bool:
    """Gate for a minimal-spline edge: the basis builds, values are finite, partition of unity on [a, b]."""
    try:
        F = features(s, np.linspace(s.a, s.b, n_check))
    except (ValueError, RuntimeError, ZeroDivisionError, FloatingPointError):
        return False
    if not np.all(np.isfinite(F)):
        return False
    return float(np.max(np.abs(F.sum(axis=1) - 1.0))) <= tol
