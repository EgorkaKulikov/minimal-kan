"""The 8 methods of T-ML-10, their K = 16 selection grids and model builders.

A configuration is a dict; its size parameter (n, num, G, m, deg, width) is NOT part
of the grid: it is chosen by ``budget.match_params`` for the cell's P.
phi-hat uses the families of paper M: B, T_gamma, H_{k,k}, EP = span{1, e^{-pt}, e^{-qt}}
(code: l1 = -p, l2 = -q), ET = span{1, e^{-mu t} cos(gamma t), e^{-mu t} sin(gamma t)}.

Initialisation of the own edges (phi-hat and B), variant (b) of rule 13 (decision of the
author, reports/rule-conflicts.md, 2026-10-21): c_j ~ N(0, sigma_phi^2) with
sigma_phi = sigma_ref * s_B / s_phi, s_phi = sqrt(mean_x sum_j omega_j(x)^2) over 2001
uniform points of the edge domain, s_B the same for B with the same n on [-1, 1]. Only one
scalar per basis is computed; coefficients are never fitted to a function. sigma_ref = 0.3
for phi-hat; for B it is 0.1 x init (the selection axis init in {1, 3}), so B is unchanged.
"""
from __future__ import annotations

import functools
import itertools
import math
from typing import Dict, List, Optional, Tuple

METHODS = ["phi_hat", "B", "pykan", "effkan", "rbf", "cheb", "fourier", "mlp"]


def _grid(**axes) -> List[Dict]:
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*(axes[k] for k in keys))]


def wide_input(widths: Optional[List[int]]) -> bool:
    """True if some layer has input dimension > 2 (the FastKAN LayerNorm is applicable there)."""
    return widths is not None and any(i > 2 for i in widths[:-1])


def grids(widths: Optional[List[int]] = None) -> Dict[str, List[Dict]]:
    """K = 16 selection grids. r11 (finding NM3 of plan-critique-protocols-10): the RBF-KAN grid
    depends on the architecture. With a layer of input dimension > 2 ([2, 5, 1]): width x centres x
    LayerNorm {on, off}, base branch on. Otherwise ([1, 1], [2, 1], widths=None): width x centres x
    base {on, off} - the grid of the T-ML-10 pilot (LayerNorm is not applicable on inputs <= 2, so an
    LN axis would only duplicate configurations). Configuration ids are per architecture."""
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
        "rbf": (_grid(width=(0.5, 0.75, 1.0, 1.5), centers=(1.0, 2.0), ln=(True, False), base=(True,))
                if wide_input(widths) else
                _grid(width=(0.5, 0.75, 1.0, 1.5), centers=(1.0, 2.0), base=(True, False))),
        "cheb": _grid(a=(1.0, 1.1, 1.25, 1.5), tanh=(True, False), init=(1.0, 3.0)),
        "fourier": _grid(w0=(0.5, 1.0, 1.5, 2.0, 3.0, math.pi, 4.0, 5.0), smooth=(True, False)),
        "mlp": _grid(depth=(1, 2, 3, 4), act=("silu", "tanh", "relu", "gelu")),
    }
    for m, lst in g.items():
        assert len(lst) == 16, (m, len(lst))
    return g


def rbf_fallback_grid() -> List[Dict]:
    """r12 (plan-critique-protocols-11, m4): the declared RBF-KAN fallback grid on [2, 5, 1] if the r11
    LN grid loses more than 10 % to the best r7 arm (T-ML-10-p7). It stays at 16 configurations: width x
    centres x base {on, off} at LayerNorm off - the LN-on half of the r11 grid is replaced, not added,
    so every method keeps the equal K = 16 of the selection."""
    return _grid(width=(0.5, 0.75, 1.0, 1.5), centers=(1.0, 2.0), ln=(False,), base=(True, False))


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


SIGMA_REF_PHI = 0.3
N_SCALE_PTS = 2001


def _kw(cfg: Dict) -> Tuple:
    f = cfg["family"]
    kw = {"B": {}, "T": {"gamma": cfg.get("gamma")},
          "H": {"p": cfg.get("kappa"), "q": cfg.get("kappa")},
          "EP": {"l1": -cfg.get("p", 0), "l2": -cfg.get("q", 0)},
          "ET": {"mu": cfg.get("mu"), "gamma": cfg.get("gamma")}}[f]
    return f, tuple(sorted(kw.items()))


@functools.lru_cache(maxsize=None)
def basis_scale(family: str, kw: Tuple, n: int, a: float = -1.0, b: float = 1.0) -> float:
    """s_phi = sqrt(mean_x sum_j omega_j(x)^2) on N_SCALE_PTS uniform points of [a, b]."""
    import torch
    from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
    bc = BasisConfig(family, n=n, a=a, b=b, **dict(kw))
    t = torch.linspace(a, b, N_SCALE_PTS, dtype=torch.float64)
    W = MinimalSplineBasis(bc).basis(t)
    return float(torch.sqrt((W ** 2).sum(-1).mean()))


def own_sigma(method: str, cfg: Dict, size: int) -> Tuple[float, float, float]:
    """(sigma_phi, s_phi, s_B) of the own edges, variant (b) of rule 13."""
    s_B = basis_scale("B", (), size)
    if method == "phi_hat":
        f, kw = _kw(cfg)
        s_phi = basis_scale(f, kw, size)
        return SIGMA_REF_PHI * s_B / s_phi, s_phi, s_B
    d = cfg["delta"]
    s_phi = basis_scale("B", (), size, -1.0 - d, 1.0 + d)
    return 0.1 * cfg["init"] * s_B / s_phi, s_phi, s_B


def build(method: str, cfg: Dict, widths: List[int], size: int, rbf_layernorm: bool = True):
    """Model for one configuration; the global torch seed must be set by the caller.

    The attribute ``init_info`` of the model records the initialisation scale.
    rbf_layernorm=False switches off the FastKAN LayerNorm (control of check N5 only).
    """
    import torch
    if method in ("phi_hat", "B"):
        from minimal_kan.core.minimal_spline_basis import BasisConfig
        from minimal_kan.core.kan_model import MinimalSplineKAN
        from minimal_kan.core.init_schemes import InitConfig
        sigma, s_phi, s_B = own_sigma(method, cfg, size)
        if method == "phi_hat":
            f, kw = _kw(cfg)
            bc = BasisConfig(f, n=size, **dict(kw))
            model = MinimalSplineKAN(widths, bc, use_base=False,
                                     init=InitConfig(scheme="coef", sigma=sigma))
        else:
            d = cfg["delta"]
            bc = BasisConfig("B", n=size, a=-1.0 - d, b=1.0 + d)
            model = MinimalSplineKAN(widths, bc, use_base=cfg["base"],
                                     init=InitConfig(scheme="coef", sigma=sigma))
        model.init_info = {"sigma_init": sigma, "s_phi": s_phi, "s_B": s_B}
        return model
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
        return eo.Stack([eo.RBFLayer(i, o, size, cfg["width"], (-c, c), cfg["base"],
                                     layernorm=(i > 2) and rbf_layernorm and cfg.get("ln", True))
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


def budget_size(method: str, cfg: Dict, widths: List[int], P: int, rbf_layernorm: bool = True):
    from .budget import match_params
    return match_params(method, cfg, widths, P, layernorm=rbf_layernorm and cfg.get("ln", True))


def n_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
