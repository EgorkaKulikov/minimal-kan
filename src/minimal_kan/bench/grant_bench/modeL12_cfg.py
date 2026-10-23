"""Mode L of protocol T-ML-12 (r9 scheme, r11 amendments): methods, selection configurations,
admissibility.

Every method has one *space axis* (lattice12.STAGE1_AXIS / PHI_STAGE1). Stage 1 = 10
configurations along the axis, stage 2 = 6 configurations = winner x lattice12.MULT along the same
axis (phi_hat: all shape parameters x MULT; winner B: domain margin in lattice12.DELTA2). The
scheme is identical for all methods (finding M2 of plan-critique-protocols-8).

A configuration is a dict {"kind", "a", "b", **shape} that ``to_spec`` turns into an EdgeSpec.
Admissibility (T-ML-12b-p9): phi_hat configurations with |lambda| h > 2 are excluded (P-2) and ET
with gamma (b - a) >= pi (P-3); every minimal-spline configuration must pass edges12.ms_valid.
Fourier: the r9 axis w0 gives the 'extended' Fourier edge (no forced periodicity on [-1, 1]);
the periodic arm (axis = period, starting at the interval length 2, as in scout-2) is the
optional method 'fourier_per' (reported, not part of H12: T-ML-12b-p9 lists one Fourier method).
RBF: the r9 axis is the width ratio only; LayerNorm is a mode-A option and has no effect on a
linear edge, so mode L has no LayerNorm axis (noted in the pilot report).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from minimal_kan.bench.grant_bench import edges12 as E
from minimal_kan.bench.grant_bench import lattice12 as L

# r10 (minor m-a): the periodic Fourier arm is a declared full baseline (best base of scout-2)
METHODS = ("phi_hat", "B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")
OPTIONAL = ()
KIND = {"phi_hat": "ms", "B": "ms", "bspl3": "bspl", "cheb": "cheb", "fourier": "fourier",
        "rbf": "rbf", "fourier_per": "fourier"}
LAM_H_MAX = 2.0
# periodic Fourier arm: axis = period on [-1, 1] (2 = exact periodicity); stage 2 = winner x MULT
FOURIER_PER_AXIS = (2.0, 2.05, 2.1, 2.15, 2.2, 2.3, 2.4, 2.5, 2.75, 3.0)


def _phi_cfg(c: Dict[str, object], delta: float = 0.0) -> Dict[str, object]:
    """lattice12 phi_hat configuration -> edge configuration (EP (p, q) = (1, e^{-pt}, e^{-qt}))."""
    fam = c["family"]
    out = {"kind": "ms", "a": -1.0 - delta, "b": 1.0 + delta, "family": fam}
    if fam == "T":
        out["gamma"] = float(c["gamma"])
    elif fam == "H":
        out["p"] = float(c["kappa"])
    elif fam == "EP":
        out["l1"], out["l2"] = -float(c["p"]), -float(c["q"])
    elif fam == "ET":
        out["mu"], out["gamma"] = float(c["mu"]), float(c["gamma"])
    return out


def _axis_cfg(method: str, v: float) -> Dict[str, object]:
    if method == "B":
        return {"kind": "ms", "a": -1.0 - v, "b": 1.0 + v, "family": "B", "axis": v}
    if method == "bspl3":
        return {"kind": "bspl", "a": -1.0 - v, "b": 1.0 + v, "k": 3, "axis": v}
    if method == "cheb":
        return {"kind": "cheb", "a": -v, "b": v, "axis": v}
    if method == "fourier":
        return {"kind": "fourier", "a": -1.0, "b": 1.0, "period": 2.0 * math.pi / v, "axis": v}
    if method == "fourier_per":
        return {"kind": "fourier", "a": -1.0, "b": 1.0, "period": v, "axis": v}
    if method == "rbf":
        return {"kind": "rbf", "a": -1.0, "b": 1.0, "width_ratio": v, "axis": v}
    raise ValueError(method)


def stage1(method: str) -> List[Dict[str, object]]:
    """The 10 stage-1 configurations of a method (declared lattices of lattice12)."""
    if method == "phi_hat":
        out = []
        for c in L.PHI_STAGE1:
            d = _phi_cfg(c)
            d["lat"] = dict(c)
            out.append(d)
        return out
    axis = FOURIER_PER_AXIS if method == "fourier_per" else L.STAGE1_AXIS[method]
    return [_axis_cfg(method, v) for v in axis]


def stage2(method: str, winner: Dict[str, object]) -> List[Dict[str, object]]:
    """The 6 stage-2 configurations: winner x MULT along the method's axis."""
    if method == "phi_hat":
        lat = winner["lat"]
        out = []
        if lat["family"] == "B":
            for dl in L.DELTA2:
                d = _phi_cfg(lat, delta=dl)
                d["lat"] = dict(lat)
                d["delta"] = dl
                out.append(d)
            return out
        for m in L.MULT:
            lm = L._scaled(lat, m)
            d = _phi_cfg(lm)
            d["lat"] = lm
            out.append(d)
        return out
    if method in ("B", "bspl3") and float(winner["axis"]) == 0.0:
        # delta = 0 x MULT would repeat one configuration six times; the declared stage 2 of a
        # zero margin is DELTA2 - the same rule phi_hat uses for its winner B (equal scheme).
        return [_axis_cfg(method, d) for d in L.DELTA2]
    if method == "cheb":
        # r11 (minor of plan-critique-protocols-10): the Chebyshev axis is a domain margin
        # a = 1 + m, as for B; stage 2 multiplies the margin (zero margin -> DELTA2), never a < 1
        # (a x {0.7, 0.8, 0.9} was narrower than the data: empty configurations).
        m = float(winner["axis"]) - 1.0
        margins = L.DELTA2 if m <= 1e-12 else tuple(m * k for k in L.MULT)
        return [_axis_cfg(method, 1.0 + d) for d in margins]
    return [_axis_cfg(method, float(winner["axis"]) * m) for m in L.MULT]


def shape_of(cfg: Dict[str, object]) -> Dict[str, object]:
    skip = ("kind", "a", "b", "axis", "lat", "delta")
    return {k: v for k, v in cfg.items() if k not in skip}


def to_spec(cfg: Dict[str, object], K: int) -> E.EdgeSpec:
    return E.spec(str(cfg["kind"]), K, a=float(cfg["a"]), b=float(cfg["b"]), **shape_of(cfg))


def lam_abs(cfg: Dict[str, object]) -> float:
    fam = cfg.get("family")
    if fam == "T":
        return float(cfg["gamma"])
    if fam == "H":
        return float(cfg["p"])
    if fam == "EP":
        return max(abs(float(cfg["l1"])), abs(float(cfg["l2"])))
    if fam == "ET":
        return math.hypot(float(cfg["mu"]), float(cfg["gamma"]))
    return 0.0


def admissible(cfg: Dict[str, object], K: int, p3: bool = True) -> bool:
    """P-2 (|lambda| h <= 2), P-3 (ET: gamma (b - a) < pi) and ms_valid for ms edges."""
    if cfg["kind"] != "ms":
        return True
    a, b = float(cfg["a"]), float(cfg["b"])
    h = (b - a) / (K - 2)
    if lam_abs(cfg) * h > LAM_H_MAX + 1e-12:
        return False
    if p3 and cfg.get("family") == "ET" and float(cfg["gamma"]) * (b - a) >= math.pi:
        return False
    return E.ms_valid(to_spec(cfg, K))


def K_for_budget(method: str, P: int, dim: int) -> Optional[int]:
    """Columns per edge with n_params <= P (RBF has no constant column)."""
    c = 0 if KIND[method] == "rbf" else 1
    return E.feasible_K(KIND[method], (P - 1) // dim + c)


def describe(cfg: Dict[str, object]) -> str:
    sh = shape_of(cfg)
    p = ",".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in sh.items())
    return f"{cfg['kind']}[{p}][{float(cfg['a']):.3g},{float(cfg['b']):.3g}]"
