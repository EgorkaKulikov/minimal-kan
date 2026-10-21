"""Targets of protocol T-ML-12 (parameter efficiency): registry by name, analytic formulas.

Classes (grant application 26-21-00281, section 4.11 item 4): polynomial, harmonic, exponential,
mixed (oscillation / damping plus a kink or a narrow Gaussian peak) in one variable; additive,
separable and compositional in two variables. Every target is normalised to sup |f| = 1 on its
domain [-1, 1]^d (the factor is computed once on a dense grid and stored).

No boundary-layer targets (steep e^{-k(u+1)} profiles, Shishkin meshes): they belong to the
second year (coordination/year2-boundary.md). The "local features" here are a kink |x - x0| and a
Gaussian peak of width 0.05, both inside the interval.

``oracle`` gives, per coordinate, the generating space that contains the dominant component
(family and shape parameters of ``edges12``); it is used only by tests and by the analysis, never
by the methods.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

Fn = Callable[[np.ndarray], np.ndarray]


@dataclass
class Target:
    name: str
    cls: str                       # polynomial | harmonic | exponential | mixed | additive | separable | compositional
    dim: int
    raw: Callable[[np.ndarray], np.ndarray]          # X (N, dim) -> (N,), before normalisation
    components: Optional[List[Fn]] = None            # additive targets: raw f_i(x_i)
    oracle: Optional[List[Dict[str, object]]] = None
    scale: float = field(default=float("nan"))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[1] != self.dim:
            X = X.reshape(-1, self.dim)
        return self.raw(X) / self.scale


def _norm_scale(raw, dim: int) -> float:
    if dim == 1:
        x = np.linspace(-1.0, 1.0, 40001)[:, None]
    else:
        g = np.linspace(-1.0, 1.0, 801)
        A, B = np.meshgrid(g, g, indexing="ij")
        x = np.stack([A.ravel(), B.ravel()], axis=1)
    return float(np.max(np.abs(raw(x))))


REGISTRY: Dict[str, Target] = {}


def _reg(t: Target) -> None:
    t.scale = _norm_scale(t.raw, t.dim)
    REGISTRY[t.name] = t


def _1d(f: Fn) -> Callable[[np.ndarray], np.ndarray]:
    return lambda X: f(X[:, 0])


# ---------------- one variable ----------------
_reg(Target("poly_cubic", "polynomial", 1, _1d(lambda x: x**3 - 0.5 * x**2 + 0.2 * x),
            oracle=[{"family": "B"}]))
_reg(Target("harm_w6", "harmonic", 1, _1d(lambda x: np.sin(6 * x) + 0.5 * np.cos(6 * x)),
            oracle=[{"family": "T", "gamma": 6.0}]))
_reg(Target("harm_w12", "harmonic", 1, _1d(lambda x: np.sin(12 * x) - 0.3 * np.cos(12 * x)),
            oracle=[{"family": "T", "gamma": 12.0}]))
_reg(Target("exp_pair", "exponential", 1, _1d(lambda x: np.exp(1.5 * x) + 0.6 * np.exp(-2.0 * x)),
            oracle=[{"family": "EP", "l1": -2.0, "l2": 1.5}]))
_reg(Target("damped_osc", "exponential", 1, _1d(lambda x: np.exp(-x) * np.sin(8 * x)),
            oracle=[{"family": "ET", "mu": 1.0, "gamma": 8.0}]))
_reg(Target("mixed_osc_kink", "mixed", 1,
            _1d(lambda x: np.sin(8 * x) + 0.4 * np.abs(x - 0.3)),
            oracle=[{"family": "T", "gamma": 8.0}]))
_reg(Target("mixed_damped_peak", "mixed", 1,
            _1d(lambda x: np.exp(-0.8 * x) * np.cos(10 * x)
                + 0.5 * np.exp(-((x - 0.2) / 0.05) ** 2)),
            oracle=[{"family": "ET", "mu": 0.8, "gamma": 10.0}]))
_reg(Target("mixed_osc_poly", "mixed", 1,
            _1d(lambda x: np.sin(10 * x) + 0.3 * x**2 - 0.2 * x),
            oracle=[{"family": "T", "gamma": 10.0}]))

# ---------------- two variables ----------------
_add1 = [lambda x: np.sin(6 * x), lambda x: np.exp(1.5 * x)]
_reg(Target("add2d_harm_exp", "additive", 2,
            lambda X: _add1[0](X[:, 0]) + _add1[1](X[:, 1]), components=_add1,
            oracle=[{"family": "T", "gamma": 6.0}, {"family": "EP", "l1": -1.0, "l2": 1.5}]))
_add2 = [lambda x: np.sin(8 * x) + 0.4 * np.abs(x - 0.3), lambda x: np.exp(-x) * np.sin(8 * x)]
_reg(Target("add2d_mixed", "additive", 2,
            lambda X: _add2[0](X[:, 0]) + _add2[1](X[:, 1]), components=_add2,
            oracle=[{"family": "T", "gamma": 8.0}, {"family": "ET", "mu": 1.0, "gamma": 8.0}]))
_reg(Target("sep2d_harm", "separable", 2,
            lambda X: np.sin(6 * X[:, 0]) * np.cos(4 * X[:, 1])))
_reg(Target("comp2d_harm", "compositional", 2,
            lambda X: np.sin(3.0 * (X[:, 0] + X[:, 1] ** 2))))


def get(name: str) -> Target:
    return REGISTRY[name]


def names(cls: Optional[str] = None, dim: Optional[int] = None) -> List[str]:
    return [n for n, t in REGISTRY.items()
            if (cls is None or t.cls == cls) and (dim is None or t.dim == dim)]


def sample(name: str, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """n uniform points in [-1, 1]^d (seed of the data) and target values."""
    t = get(name)
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, t.dim))
    return X, t(X)
