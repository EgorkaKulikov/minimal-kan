"""T-ML-10 models: targets, selection grids, parameter matching and builders of the 8 methods.

Ported from the former ``minimal_kan.bench.grant_bench.{targets10, methods, budget, edges_own}`` at the
code state of the pilot (commit afa269c: own edges initialised N(0, sigma^2) with sigma = 0.1 (phi-hat) and
0.1 x init (B), no FastKAN LayerNorm) and of check N5 (commit a9be61b: LayerNorm on inputs > 2 switchable).
Models are built only from ``minimal_kan.nn`` (phi-hat, B) and ``minimal_kan.baselines`` (the rivals); the
minimal-spline families use the generating spaces of ``minimal_kan_bench.methods.generating_for``
(T and H in the stable local frames -- same spaces as the former classical frames).
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Tuple

import torch

F64 = torch.float64
METHODS = ["phi_hat", "B", "pykan", "effkan", "rbf", "cheb", "fourier", "mlp"]

# -- targets (former targets10: sup|f| on 4001 points in 1-D, 401 x 401 in 2-D) --------------------------
_RAW = {
    "a1": (1, lambda x: torch.sin(3.3 * x[:, 0] + 0.4)),
    "comp2d_harm": (2, lambda x: torch.sin(2 * (x[:, 0] + x[:, 1]) + 4)),
}
ARCH = {"a1": [1, 1], "comp2d_harm": [2, 5, 1]}
_SUP: Dict[str, float] = {}


def target_dim(name: str) -> int:
    return _RAW[name][0]


def target_values(name: str, x: torch.Tensor) -> torch.Tensor:
    """f(x) / sup|f|, shape (B, 1) (former targets10.target)."""
    d, f = _RAW[name]
    if name not in _SUP:
        if d == 1:
            g = torch.linspace(-1, 1, 4001, dtype=F64)[:, None]
        else:
            t = torch.linspace(-1, 1, 401, dtype=F64)
            g = torch.cartesian_prod(t, t)
        _SUP[name] = float(f(g).abs().max())
    return (f(x) / _SUP[name])[:, None]


def make_data(name: str, data_seed: int) -> Dict[str, torch.Tensor]:
    """One draw of 3000 points: 800 train, 200 validation, 2000 test (former train.make_data)."""
    g = torch.Generator().manual_seed(int(data_seed))
    x = 2 * torch.rand(3000, target_dim(name), generator=g, dtype=F64) - 1
    y = target_values(name, x)
    return {"x_tr": x[:800], "y_tr": y[:800], "x_val": x[800:1000], "y_val": y[800:1000],
            "x_te": x[1000:], "y_te": y[1000:]}


# -- selection grids (K = 16 per method) ---------------------------------------------------------------
def _grid(**axes) -> List[Dict]:
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*(axes[k] for k in keys))]


def grids() -> Dict[str, List[Dict]]:
    """The grids of the pilot (former methods.grids() at afa269c; RBF: width x centres x base)."""
    phi = [{"family": "B"}]
    phi += [{"family": "T", "gamma": g} for g in (1, 2, 3, 4, 5)]
    phi += [{"family": "H", "kappa": k} for k in (1, 2, 3, 4)]
    phi += [{"family": "EP", "p": p, "q": q} for p, q in ((0.5, 1.5), (1, 3), (2, 4))]
    phi += [{"family": "ET", "mu": m, "gamma": g} for m, g in ((0.5, 1), (1, 1.4), (1.5, 1.5))]
    g = {"phi_hat": phi,
         "B": _grid(delta=(0.0, 0.05, 0.1, 0.2), base=(False, True), init=(1.0, 3.0)),
         "pykan": _grid(k=(1, 2, 3, 4), grid_range=(1.0, 1.2), base=(True, False)),
         "effkan": _grid(k=(1, 2, 3, 4), grid_range=(1.0, 1.2), base=(True, False)),
         "rbf": _grid(width=(0.5, 0.75, 1.0, 1.5), centers=(1.0, 2.0), base=(True, False)),
         "cheb": _grid(a=(1.0, 1.1, 1.25, 1.5), tanh=(True, False), init=(1.0, 3.0)),
         "fourier": _grid(w0=(0.5, 1.0, 1.5, 2.0, 3.0, math.pi, 4.0, 5.0), smooth=(True, False)),
         "mlp": _grid(depth=(1, 2, 3, 4), act=("silu", "tanh", "relu", "gelu"))}
    for m, lst in g.items():
        assert len(lst) == 16, (m, len(lst))
    return g


def lam_abs(cfg: Dict) -> float:
    """max |root| of the phi-hat family (rule |lambda| h <= 2, P-2)."""
    f = cfg["family"]
    if f == "B":
        return 0.0
    if f in ("T",):
        return float(cfg["gamma"])
    if f == "H":
        return float(cfg["kappa"])
    if f == "EP":
        return float(max(cfg["p"], cfg["q"]))
    return math.hypot(cfg["mu"], cfg["gamma"])


# -- parameter matching (former budget.py): the size parameter with |P_act - P| <= 5 % P ------------------
TOL = 0.05
MIN_SIZE = {"phi_hat": 3, "B": 3, "pykan": 1, "effkan": 1, "rbf": 2, "cheb": 1, "fourier": 1, "mlp": 1}


def _edges_outputs(widths: List[int]) -> Tuple[int, int]:
    return sum(a * b for a, b in zip(widths[:-1], widths[1:])), sum(widths[1:])


def count(method: str, cfg: Dict, widths: List[int], size: int, layernorm: bool = False) -> int:
    """Trainable parameters of a configuration with size parameter ``size`` (analytic, former count)."""
    from minimal_kan.baselines import mlp_param_count
    E, O = _edges_outputs(widths)
    if method == "phi_hat":
        return E * (size + 2)
    if method == "B":
        return E * (size + 2 + int(cfg["base"]))
    if method in ("pykan", "effkan"):
        return E * (size + cfg["k"] + 1 + int(cfg["base"]))
    if method == "rbf":
        ln = sum(2 * i for i in widths[:-1] if i > 2 and layernorm and cfg.get("ln", True))
        return E * (size + int(cfg["base"])) + ln
    if method == "cheb":
        return E * (size + 1)
    if method == "fourier":
        return E * 2 * size + O
    if method == "mlp":
        return mlp_param_count(widths[0], widths[-1], cfg["depth"], size)
    raise ValueError(method)


def match_params(method: str, cfg: Dict, widths: List[int], P: int, layernorm: bool = False,
                 max_size: int = 5000) -> Optional[Tuple[int, int]]:
    """(size, P_act) closest to P (ties -> smaller size); None if outside +-5 %."""
    best = None
    for s in range(MIN_SIZE[method], max_size + 1):
        c = count(method, cfg, widths, s, layernorm)
        if best is None or abs(c - P) < abs(best[1] - P):
            best = (s, c)
        if c > P * (1 + TOL) + 1:
            break
    if best is None or abs(best[1] - P) > TOL * P + 1e-9:
        return None
    return best


# -- builders ------------------------------------------------------------------------------------------
def _shape(cfg: Dict) -> Dict[str, float]:
    f = cfg["family"]
    if f == "T":
        return {"gamma": float(cfg["gamma"])}
    if f == "H":
        return {"kappa": float(cfg["kappa"])}
    if f == "EP":
        return {"p": float(cfg["p"]), "q": float(cfg["q"])}
    if f == "ET":
        return {"mu": float(cfg["mu"]), "gamma": float(cfg["gamma"])}
    return {}


def build(method: str, cfg: Dict, widths: List[int], size: int, layernorm: bool = False) -> torch.nn.Module:
    """Model of one configuration; the global torch seed must be set by the caller (former build).

    phi-hat: KAN on minimal splines of the family, coefficients N(0, 0.1^2), no base term;
    B: quadratic minimal splines on [-1 - delta, 1 + delta], N(0, (0.1 init)^2), optional SiLU base
    (Xavier, clamped input); ``layernorm``: FastKAN LayerNorm of RBF-KAN on inputs of dimension > 2.
    """
    from minimal_kan import baselines as BL
    from minimal_kan import nn as N
    from ...methods import generating_for
    if method in ("phi_hat", "B"):
        if method == "phi_hat":
            g = generating_for(cfg["family"], **_shape(cfg))
            spec, base, sigma = N.EdgeSpec(g, n=int(size), a=-1.0, b=1.0), None, 0.1
        else:
            d = float(cfg["delta"])
            spec = N.EdgeSpec(generating_for("B"), n=int(size), a=-1.0 - d, b=1.0 + d)
            base, sigma = ("silu" if cfg["base"] else None), 0.1 * float(cfg["init"])
        return N.KAN(list(widths), spec, base=base, base_clamp=True, base_init="xavier",
                     init=N.InitConfig(scheme="coef", sigma=sigma, layout="edge"))
    if method == "pykan":
        r = cfg["grid_range"]
        return BL.PykanNet(widths, num=size, k=cfg["k"], grid_range=(-r, r), base=cfg["base"])
    if method == "effkan":
        r = cfg["grid_range"]
        return BL.EffKANNet(widths, grid_size=size, spline_order=cfg["k"], grid_range=(-r, r),
                            base=cfg["base"])
    pairs = list(zip(widths[:-1], widths[1:]))
    if method == "rbf":
        c = cfg["centers"]
        layers = [BL.rbf_layer(i, o, size, cfg["width"], (-c, c), cfg["base"],
                               layernorm=(i > 2) and layernorm and cfg.get("ln", True)) for i, o in pairs]
    elif method == "cheb":
        layers = [BL.cheb_layer(i, o, size, cfg["a"], cfg["tanh"], cfg["init"]) for i, o in pairs]
    elif method == "fourier":
        layers = [BL.fourier_layer(i, o, size, cfg["w0"], cfg["smooth"]) for i, o in pairs]
    elif method == "mlp":
        return BL.MLP([widths[0]] + [size] * cfg["depth"] + [widths[-1]], cfg["act"])
    else:
        raise ValueError(method)
    return BL.EdgeKAN(layers, widths=list(widths))


def n_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
