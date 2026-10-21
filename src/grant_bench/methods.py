"""The 8 methods of T-ML-10, their K = 16 selection grids and model builders.

A configuration is a dict; its size parameter (n, num, G, m, deg, width) is NOT part
of the grid: it is chosen by ``budget.match_params`` for the cell's P.
phi-hat uses the families of paper M: B, T_gamma, H_{k,k}, EP = span{1, e^{-pt}, e^{-qt}}
(code: l1 = -p, l2 = -q), ET = span{1, e^{-mu t} cos(gamma t), e^{-mu t} sin(gamma t)}.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List

METHODS = ["phi_hat", "B", "pykan", "effkan", "rbf", "cheb", "fourier", "mlp"]


def _grid(**axes) -> List[Dict]:
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*(axes[k] for k in keys))]


def grids() -> Dict[str, List[Dict]]:
    phi = [{"family": "B"}]
    phi += [{"family": "T", "gamma": g} for g in (1, 2, 3, 4, 5)]
    phi += [{"family": "H", "kappa": k} for k in (1, 2, 3, 4)]
    phi += [{"family": "EP", "p": p, "q": q} for p, q in ((0.5, 1.5), (1, 3), (2, 4))]
    phi += [{"family": "ET", "mu": m, "gamma": g} for m, g in ((0.5, 1), (1, 1.4), (1.5, 1.5))]
    g = {
        "phi_hat": phi,
        "B": _grid(delta=(0.0, 0.05, 0.1, 0.2), base=(False, True), init=(1.0, 3.0)),
        "pykan": _grid(k=(1, 2, 3, 4), grid_range=(1.0, 1.2), base=(True, False)),
        "effkan": _grid(k=(1, 2, 3, 4), grid_range=(1.0, 1.2), base=(True, False)),
        "rbf": _grid(width=(0.5, 0.75, 1.0, 1.5), centers=(1.0, 2.0), base=(True, False)),
        "cheb": _grid(a=(1.0, 1.1, 1.25, 1.5), tanh=(True, False), init=(1.0, 3.0)),
        "fourier": _grid(w0=(0.5, 1.0, 1.5, 2.0, 3.0, math.pi, 4.0, 5.0), smooth=(True, False)),
        "mlp": _grid(depth=(1, 2, 3, 4), act=("silu", "tanh", "relu", "gelu")),
    }
    for m, lst in g.items():
        assert len(lst) == 16, (m, len(lst))
    return g


def lam_abs(cfg: Dict) -> float:
    """max |root| of the phi-hat family (for the rule |lambda| h <= 2, P-2)."""
    f = cfg["family"]
    if f == "B":
        return 0.0
    if f == "T":
        return float(cfg["gamma"])
    if f == "H":
        return float(cfg["kappa"])
    if f == "EP":
        return float(max(cfg["p"], cfg["q"]))
    return math.hypot(cfg["mu"], cfg["gamma"])


def build(method: str, cfg: Dict, widths: List[int], size: int):
    """Model for one configuration; the global torch seed must be set by the caller."""
    import torch
    if method in ("phi_hat", "B"):
        from minimal_spline_basis import BasisConfig
        from kan_model import MinimalSplineKAN
        from init_schemes import InitConfig
        if method == "phi_hat":
            f = cfg["family"]
            kw = {"B": {}, "T": {"gamma": cfg.get("gamma")},
                  "H": {"p": cfg.get("kappa"), "q": cfg.get("kappa")},
                  "EP": {"l1": -cfg.get("p", 0), "l2": -cfg.get("q", 0)},
                  "ET": {"mu": cfg.get("mu"), "gamma": cfg.get("gamma")}}[f]
            bc = BasisConfig(f, n=size, **kw)
            return MinimalSplineKAN(widths, bc, use_base=False,
                                    init=InitConfig(scheme="coef", sigma=0.1))
        d = cfg["delta"]
        bc = BasisConfig("B", n=size, a=-1.0 - d, b=1.0 + d)
        return MinimalSplineKAN(widths, bc, use_base=cfg["base"],
                                init=InitConfig(scheme="coef", sigma=0.1 * cfg["init"]))
    if method == "pykan":
        from .edges_ext import PykanNet
        r = cfg["grid_range"]
        return PykanNet(widths, num=size, k=cfg["k"], grid_range=(-r, r), base=cfg["base"])
    if method == "effkan":
        from .edges_ext import EffKANNet
        r = cfg["grid_range"]
        return EffKANNet(widths, grid_size=size, spline_order=cfg["k"], grid_range=(-r, r),
                         base=cfg["base"])
    from . import edges_own as eo
    pairs = list(zip(widths[:-1], widths[1:]))
    if method == "rbf":
        c = cfg["centers"]
        return eo.Stack([eo.RBFLayer(i, o, size, cfg["width"], (-c, c), cfg["base"])
                         for i, o in pairs])
    if method == "cheb":
        return eo.Stack([eo.ChebLayer(i, o, size, cfg["a"], cfg["tanh"], cfg["init"])
                         for i, o in pairs])
    if method == "fourier":
        return eo.Stack([eo.FourierLayer(i, o, size, cfg["w0"], cfg["smooth"])
                         for i, o in pairs])
    if method == "mlp":
        return eo.MLP([widths[0]] + [size] * cfg["depth"] + [widths[-1]], cfg["act"])
    raise ValueError(method)


def budget_size(method: str, cfg: Dict, widths: List[int], P: int):
    from .budget import match_params
    return match_params(method, cfg, widths, P)


def n_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
