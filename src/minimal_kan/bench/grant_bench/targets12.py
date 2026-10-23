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
    sig: List[tuple] = field(default_factory=list)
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


# =====================================================================================
# Targets of protocol T-ML-12 r9 (finding B1 of plan-critique-protocols-8).
#
# Declared rule, fixed before any r9 run and independent of every outcome (scout included):
#  * base parameters are those of r8 (omega levels 4.3, 8.7, 15.4; rates 1.2, 3.3; kappa 2.4;
#    damping 1 (r10, N4; r9 wrongly had 0.6) and 1.1/1.3; L2 parameters 3, 2, 3, 1.5);
#  * a base parameter vector is moved by the smallest multiplicative perturbation
#    1 -+ 0.01 j (j = 0, 1, 2, ...; minus first) applied to all its lattice-parametrised
#    components at once, until lattice12.phi_hat_distance >= 5 % (lattice12.first_passing);
#  * r11 (NM1): damped components are measured against the T lattice as well (ET only at
#    P-3-admissible points); r11 (NM2): if no shift passes, lattice12.gap_midpoint replaces it;
#  * the Fourier proximity is printed, not gated (a Fourier edge with J harmonics always has
#    some j w0 near omega; exact Fourier representability needs omega = j w0 and periodicity).
# The scout targets above are kept for the scout files only (r9 = False); claims use r9 targets.
# Peak width 0.1 (decision on finding m2, coordination/year2-boundary.md, 2026-10-21).
# =====================================================================================
from minimal_kan.bench.grant_bench import lattice12 as _L

PEAK_W = 0.1
_R9: List[str] = []


def _perturb_seq(jmax: int = 60):
    yield 1.0
    for j in range(1, jmax + 1):
        yield 1.0 - 0.01 * j
        yield 1.0 + 0.01 * j


def _pick(base: Tuple[float, ...], make_sig) -> Tuple[float, ...]:
    """First perturbation m (declared order) with phi_hat_distance(sig(base * m)) >= 5 %."""
    # r10, minor m-c: the shift is capped, |m - 1| <= lattice12.MAX_SHIFT (j <= 20)
    cands = [tuple(b * m for b in base) for m in _perturb_seq(int(round(100 * _L.MAX_SHIFT)))]
    return _L.first_passing(cands, make_sig)


REPLACED: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {}


def _pick_or_replace(name: str, base: Tuple[float, ...], kinds: Tuple[str, ...], make_sig
                     ) -> Tuple[float, ...]:
    """r11 (NM2): _pick; if no shift |m - 1| <= MAX_SHIFT passes, every component is replaced by
    the declared mechanical rule lattice12.gap_midpoint (kinds: 'harm' | 'hyp' | 'exp-' | 'exp+')."""
    try:
        return _pick(base, make_sig)
    except ValueError:
        pass
    new = []
    for x, k in zip(base, kinds):
        kind, sign = (k[:-1], -1 if k.endswith("-") else 1) if k.startswith("exp") else (k, 1)
        new.append(_L.gap_midpoint(x, _L.kind_values(kind, sign)))
    new = tuple(new)
    d = _L.phi_hat_distance(make_sig(new))[0]
    if d < _L.MIN_REL_DIST:
        raise ValueError(f"{name}: replacement {new} is {d:.3%} from the lattice")
    REPLACED[name] = (tuple(base), new)
    return new


def _reg9(name, cls, dim, raw, sig, components=None):
    t = Target(name, cls, dim, raw, components=components)
    t.sig = sig
    _reg(t)
    _R9.append(name)


def _kink(x):
    return 0.5 * np.abs(x - 0.3)


def _peak(x):
    return 0.3 * np.exp(-((x - 0.2) / PEAK_W) ** 2)


# class P (polynomial): p1, p2 are verification cells (p1 in V_B; p2 in cubic B-splines and
# Chebyshev), declared before the run (finding m3); only p3 (Runge) is a comparison.
_reg9("p1", "polynomial", 1, _1d(lambda x: 1 + 0.5 * x - 0.8 * x ** 2), [("poly", 2)])
_reg9("p2", "polynomial", 1, _1d(lambda x: 0.3 * x ** 3 - x), [("poly", 3)])
_reg9("p3", "polynomial", 1, _1d(lambda x: 1.0 / (1.0 + 25.0 * x ** 2)), [])

_LEVELS = {"low": 4.3, "mid": 8.7, "high": 15.4}
_W: Dict[str, float] = {}      # harmonic frequency per level (class G and the harm part of C)
_WD: Dict[str, float] = {}     # frequency of the damped component per level (mu = MU_C)
MU_C = 1.0                     # r10, finding N4: damping e^{-t} of r8 restored (r9 had 0.6)
for _lv, _w0 in _LEVELS.items():
    (_W[_lv],) = _pick((_w0,), lambda v: [("harm", v[0])])
    (_WD[_lv],) = _pick((_w0,), lambda v: [("damped", MU_C, v[0])])

# class G (harmonic)
for _lv in _LEVELS:
    _reg9(f"g_{_lv}", "harmonic", 1, _1d(lambda x, w=_W[_lv]: np.sin(w * x + 0.4)),
          [("harm", _W[_lv])])

# class E (exponential)
# r11 (NM2): no shift |m - 1| <= 0.2 of the r8 rates (1.2, 3.3) passes; the base value is replaced
# by the declared mechanical rule (lattice12.gap_midpoint), giving (0.95, 3.525) (min distance
# 5.26 %). The ad-hoc r10 replacement (2.25, 3.97) is withdrawn. Affects e1 and a2 (not in H12).
_r1, _r2 = _pick_or_replace("e1", (1.2, 3.3), ("exp-", "exp-"),
                            lambda v: [("exp", -v[0]), ("exp", -v[1])])
_reg9("e1", "exponential", 1,
      _1d(lambda x: 0.3 + np.exp(-_r1 * x) - 0.6 * np.exp(-_r2 * x)), [("exp", -_r1), ("exp", -_r2)])
(_k2,) = _pick((2.4,), lambda v: [("hyp", v[0])])
_reg9("e2", "exponential", 1, _1d(lambda x: np.sinh(_k2 * x)), [("hyp", _k2)])
_m3, _w3 = _pick((1.1, 1.3), lambda v: [("damped", v[0], v[1])])
_reg9("e3", "exponential", 1, _1d(lambda x: np.exp(-_m3 * x) * np.sin(_w3 * x + 0.4)),
      [("damped", _m3, _w3)])

# class C (mixed, main class of H12): {harmonic, damped} x {kink, peak} x {low, mid, high} = 12
for _lv in _LEVELS:
    w, wd = _W[_lv], _WD[_lv]
    _reg9(f"c_hk_{_lv}", "mixed", 1, _1d(lambda x, w=w: np.sin(w * x + 0.4) + _kink(x)),
          [("harm", w), ("kink", 0.3)])
    _reg9(f"c_hp_{_lv}", "mixed", 1, _1d(lambda x, w=w: np.sin(w * x + 0.4) + _peak(x)),
          [("harm", w), ("peak", 0.2, PEAK_W)])
    _reg9(f"c_dk_{_lv}", "mixed", 1,
          _1d(lambda x, w=wd: np.exp(-MU_C * x) * np.sin(w * x + 0.4) + _kink(x)),
          [("damped", MU_C, wd), ("kink", 0.3)])
    _reg9(f"c_dp_{_lv}", "mixed", 1,
          _1d(lambda x, w=wd: np.exp(-MU_C * x) * np.sin(w * x + 0.4) + _peak(x)),
          [("damped", MU_C, wd), ("peak", 0.2, PEAK_W)])

# class A (additive, two variables)
_a1 = [lambda x: np.sin(_W["mid"] * x + 0.4), lambda x: np.sinh(_k2 * x)]
_reg9("a1", "additive", 2, lambda X: _a1[0](X[:, 0]) + _a1[1](X[:, 1]),
      [("harm", _W["mid"]), ("hyp", _k2)], components=_a1)
_a2 = [lambda x: np.sin(_W["mid"] * x + 0.4) + _kink(x),
       lambda x: 0.3 + np.exp(-_r1 * x) - 0.6 * np.exp(-_r2 * x)]
_reg9("a2", "additive", 2, lambda X: _a2[0](X[:, 0]) + _a2[1](X[:, 1]),
      [("harm", _W["mid"]), ("kink", 0.3), ("exp", -_r1), ("exp", -_r2)], components=_a2)
_a3 = [lambda x: np.exp(-MU_C * x) * np.sin(_WD["low"] * x + 0.4) + _peak(x),
       lambda x: 1.0 / (1.0 + 25.0 * x ** 2)]
_reg9("a3", "additive", 2, lambda X: _a3[0](X[:, 0]) + _a3[1](X[:, 1]),
      [("damped", MU_C, _WD["low"]), ("peak", 0.2, PEAK_W)], components=_a3)

# classes S/K (separable, compositional; L = 2, secondary)
(_s1,) = _pick((3.0,), lambda v: [("harm", v[0])])
_reg9("s1", "separable", 2, lambda X: np.sin(_s1 * X[:, 0]) * np.cos(_s1 * X[:, 1]), [("harm", _s1)])
(_s2,) = _pick((3.0,), lambda v: [("hyp", v[0])])
_reg9("s2", "separable", 2, lambda X: np.sinh(_s2 * X[:, 0]) * np.cosh(_s2 * X[:, 1]), [("hyp", _s2)])
(_c1,) = _pick((2.0,), lambda v: [("harm", v[0])])
_reg9("k1", "compositional", 2, lambda X: np.sin(_c1 * (X[:, 0] + X[:, 1]) + 4.0), [("harm", _c1)])
(_c2,) = _pick((1.5,), lambda v: [("hyp", v[0])])
_reg9("k2", "compositional", 2, lambda X: np.sinh(_c2 * (X[:, 0] + X[:, 1])), [("hyp", _c2)])


def r9_names(cls: Optional[str] = None) -> List[str]:
    return [n for n in _R9 if cls is None or REGISTRY[n].cls == cls]


def check_lattice(names_: Optional[List[str]] = None) -> List[Tuple[str, float, float, str]]:
    """(name, phi_hat distance, Fourier proximity, nearest point) for r9 targets.

    Raises ValueError if a target is within 5 % of the phi_hat selection lattice (finding B1).
    """
    out = []
    for n in names_ or _R9:
        sig = getattr(REGISTRY[n], "sig", [])
        d, where = _L.phi_hat_distance(sig)
        if d < _L.MIN_REL_DIST:
            raise ValueError(f"target {n} is {d:.3%} from the selection lattice: {where}")
        out.append((n, d, _L.fourier_proximity(sig), where))
    return out
