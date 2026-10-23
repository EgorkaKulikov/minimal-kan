"""Layer builders, family resolution and analytic op/memory counts of protocol T-ML-12c-p2.

Imported only by the T-ML-12c timing/analysis scripts and their tests (not by running jobs).

Methods (K = number of basis functions per edge, as in T-ML-12):
  phi_hat      MSFusedLayer, family/shape = modal 'chosen' of T-ML-12 at the node (p2, M3)
  phi_hat_lib  MinimalSplineKANLayer, eval_mode='sparse' (descriptive)
  bspl2_s, bspl3_s  SparseBSplineLayer k = 2, 3 (control: sparse = equally local)
  bspl3_effkan efficient_kan.KANLinear (dense Cox-de Boor; descriptive)
  cheb_loop    edges_own.ChebLayer (three-term recurrence in a Python loop, as ChebyKAN)
  cheb_vec     ChebVecLayer: T_k(s) = cos(k arccos s), vectorized (as ChebyKAN alternatives)
  cheb         cost = min(cheb_loop, cheb_vec) per (K, mode) (p2, M1; declared)
  fourier, fourier_per  edges_own.FourierLayer (same cost; one timing)
  rbf          edges_own.RBFLayer, base off, no LayerNorm (d_in <= 2)
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

GLOBAL_BASES = ("cheb", "fourier", "fourier_per", "rbf")
TIMED = ("phi_hat", "phi_hat_lib", "bspl2_s", "bspl3_s", "bspl3_effkan", "cheb_loop", "cheb_vec",
         "fourier", "rbf")
# default shapes when a family is forced (stub / tests); cost depends on the kind of functions only
DEFAULT_SHAPE = {"B": {}, "T": dict(gamma=3.0), "H": dict(p=2.0, q=2.0),
                 "EP": dict(l1=-1.0, l2=-3.0), "ET": dict(mu=1.0, gamma=3.0)}


def parse_chosen(desc: str) -> Tuple[str, Dict[str, float]]:
    """'ms[family=EP,l1=-1,l2=-3][-1,1]' -> ('EP', {'l1': -1.0, 'l2': -3.0})."""
    m = re.match(r"ms\[(.*?)\]", desc)
    if not m:
        raise ValueError(f"not a phi_hat description: {desc!r}")
    kv = dict(p.split("=", 1) for p in m.group(1).split(",") if "=" in p)
    fam = kv.pop("family")
    shape = {k: float(v) for k, v in kv.items() if k in ("gamma", "p", "q", "l1", "l2", "mu")}
    return fam, shape


def modal_family(chosen_lists: List[List[str]]) -> Tuple[str, Dict[str, float]]:
    """Modal family over seeds (ties -> alphabetical); shape = first seed with that family (p2, M3).

    Each element is the 'chosen' list of one seed (one description per input coordinate). For d_in = 2
    the cost class is the worst (most transcendental calls) family over coordinates of that seed.
    """
    fams = []
    for ch in chosen_lists:
        fs = [parse_chosen(c) for c in ch]
        fams.append(max(fs, key=lambda f: TRANSC[f[0]]))
    cnt = Counter(f for f, _ in fams)
    top = max(cnt.values())
    fam = sorted(f for f, c in cnt.items() if c == top)[0]
    shape = next(s for f, s in fams if f == fam)
    return fam, shape


# transcendental calls per input in the generating vector function (local coordinates)
TRANSC = {"B": 0, "T": 2, "H": 2, "EP": 2, "ET": 4}


class ChebVecLayer(nn.Module):
    """Chebyshev edge with T_k(s) = cos(k arccos s), s = tanh(x)/a (same space as edges_own.ChebLayer)."""

    def __init__(self, n_in, n_out, deg, a=1.0, use_tanh=True, dtype=torch.float64):
        super().__init__()
        self.deg, self.a, self.use_tanh = deg, float(a), bool(use_tanh)
        self.coef = nn.Parameter(torch.randn(n_out, n_in, deg + 1, dtype=dtype) / (n_in * (deg + 1)))
        self.register_buffer("k", torch.arange(deg + 1, dtype=dtype))

    def feats(self, x):
        s = (torch.tanh(x) if self.use_tanh else x) / self.a
        s = s.clamp(-1.0, 1.0)
        return torch.cos(self.k * torch.acos(s)[..., None])

    def forward(self, x):
        return torch.einsum("bpk,qpk->bq", self.feats(x), self.coef)


def make(method: str, K: int, d_in: int, dtype, family: Optional[str] = None,
         shape: Optional[Dict[str, float]] = None) -> nn.Module:
    from minimal_kan.core.minimal_spline_basis import BasisConfig
    from minimal_kan.bench.grant_bench import edges_own as eo
    from minimal_kan.bench.grant_bench.ms_fused import MSFusedLayer
    from minimal_kan.bench.grant_bench.sparse_bspline import SparseBSplineLayer
    if method in ("phi_hat", "phi_hat_lib"):
        fam = family or "T"
        kw = dict(DEFAULT_SHAPE[fam] if shape is None else shape)
        if fam == "H" and "q" not in kw:   # T-ML-12 H edges are H_{p,p} (grant_bench.edges12.ms_config)
            kw["q"] = kw["p"]
        n = max(3, K - 2)
        if method == "phi_hat":
            # basis evaluated in float64 (library precondition); coefficients in the mode's precision
            return MSFusedLayer(d_in, 1, BasisConfig(fam, n=n, **kw)).to(dtype)
        from minimal_kan.core.kan_layer import MinimalSplineKANLayer
        lay = MinimalSplineKANLayer(d_in, 1, BasisConfig(fam, n=n, eval_mode="sparse", **kw),
                                    use_base=False)
        return lay
    if method in ("bspl2_s", "bspl3_s"):
        k = int(method[4])
        return SparseBSplineLayer(d_in, 1, max(1, K - k), k, dtype=dtype)
    if method == "bspl3_effkan":
        from efficient_kan import KANLinear
        old = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            return KANLinear(d_in, 1, grid_size=max(1, K - 3), spline_order=3, grid_range=[-1, 1])
        finally:
            torch.set_default_dtype(old)
    if method == "cheb_loop":
        return eo.ChebLayer(d_in, 1, max(1, K - 1), 1.0, True, 1.0).to(dtype)
    if method == "cheb_vec":
        return ChebVecLayer(d_in, 1, max(1, K - 1), dtype=dtype)
    if method in ("fourier", "fourier_per"):
        return eo.FourierLayer(d_in, 1, max(1, (K - 1) // 2), math.pi, False).to(dtype)
    if method == "rbf":
        return eo.RBFLayer(d_in, 1, max(2, K), 1.0, (-1.0, 1.0), False, layernorm=False).to(dtype)
    raise ValueError(method)


def ops_per_input(method: str, K: int, family: str = "T") -> Dict[str, float]:
    """Analytic forward operations per input and edge (protocol p2 §6); transcendental separately."""
    if method.startswith("phi_hat"):
        return {"arith": 30.0, "transc": float(TRANSC[family]), "stored": 3.0}
    if method.startswith("bspl"):
        k = 2 if method.startswith("bspl2") else 3
        if method == "bspl3_effkan":
            return {"arith": float(3 * (K + 3) * (k + 1) + 2 * K), "transc": 0.0, "stored": float(K)}
        return {"arith": float(2 + (k + 1) ** 2 + 2 * (k + 1)), "transc": 0.0, "stored": float(k + 1)}
    if method == "cheb_loop":
        return {"arith": float(3 * max(K - 2, 0) + 2 * K), "transc": 1.0, "stored": float(K)}
    if method == "cheb_vec":
        return {"arith": float(3 * K), "transc": float(2 + K), "stored": float(K)}
    if method in ("fourier", "fourier_per"):
        return {"arith": float(2 * K + 2), "transc": float(K - 1), "stored": float(K)}
    if method == "rbf":
        return {"arith": float(5 * K), "transc": float(K), "stored": float(K)}
    raise ValueError(method)


def memory_per_input(method: str, K: int, prec_bytes: int, family: str = "T") -> Dict[str, float]:
    """Stored basis values (forward activations needed for backward) per input and edge, and bytes."""
    o = ops_per_input(method, K, family)
    vals = o["stored"] * (2 if method.startswith(("phi_hat", "bspl2_s", "bspl3_s")) else 1)  # + derivs
    idx_bytes = 8 * o["stored"] if method.startswith(("phi_hat", "bspl2_s", "bspl3_s")) else 0.0
    return {"values": vals, "bytes": vals * prec_bytes + idx_bytes}
