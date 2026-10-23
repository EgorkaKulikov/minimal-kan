"""Parameter matching for T-ML-10: the size parameter with |P_act - P| <= 5 % P.

Analytic counts (verified against built models in tests/bench/test_bench_grids_counts_stats.py).
E = number of edges, O = number of outputs (sum over layers).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .edges_own import mlp_param_count

TOL = 0.05
MIN_SIZE = {"phi_hat": 3, "B": 3, "pykan": 1, "effkan": 1, "rbf": 2, "cheb": 1,
            "fourier": 1, "mlp": 1}


def _eo(widths: List[int]) -> Tuple[int, int]:
    return (sum(a * b for a, b in zip(widths[:-1], widths[1:])), sum(widths[1:]))


def count(method: str, cfg: Dict, widths: List[int], size: int, layernorm: bool = True) -> int:
    E, O = _eo(widths)
    if method == "phi_hat":
        return E * (size + 2)
    if method == "B":
        return E * (size + 2 + int(cfg["base"]))
    if method == "pykan":
        return E * (size + cfg["k"] + 1 + int(cfg["base"]))
    if method == "effkan":
        return E * (size + cfg["k"] + 1 + int(cfg["base"]))
    if method == "rbf":
        ln = sum(2 * i for i in widths[:-1] if i > 2 and layernorm and cfg.get("ln", True))  # FastKAN LayerNorm (affine); r10 axis ln
        return E * (size + int(cfg["base"])) + ln
    if method == "cheb":
        return E * (size + 1)
    if method == "fourier":
        return E * 2 * size + O
    if method == "mlp":
        return mlp_param_count(widths[0], widths[-1], cfg["depth"], size)
    raise ValueError(method)


def match_params(method: str, cfg: Dict, widths: List[int], P: int,
                 max_size: int = 5000, layernorm: bool = True) -> Optional[Tuple[int, int]]:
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
