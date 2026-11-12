"""One unit of work per block of the heterogeneous-edges study (former ``run_e12_*.py``); each returns the
dict stored for that unit in the former raw files (``metrics`` of a record) -- see ``_task``."""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence

from . import _edges as E
from ._pilot import depth_pilot
from ._targets import AdditiveTarget

VARIANTS = {"base": {}, "seed+1": {"seed_fit": E.SEED_FIT + 1}, "seed+2": {"seed_fit": E.SEED_FIT + 2},
            "n_fit=3000": {"n_fit": 3000}, "n_fit=12000": {"n_fit": 12000}}
UNIFORM = ("uni-T", "uni-H", "uni-B")


def edges_cell(tgt: AdditiveTarget, tag: str, n: int) -> Dict[str, Any]:
    return E.e0_additive(E.edge_specs(tag, tgt), n, tgt)


def stability_cell(tgt: AdditiveTarget, tag: str, variant: str, n: int) -> Dict[str, Any]:
    return {"rel_l2": E.e0_additive(E.edge_specs(tag, tgt), n, tgt, **VARIANTS[variant])["rel_l2"]}


def select_cell(tgt: AdditiveTarget, n: int, t_shapes: Sequence[float], h_shapes: Sequence[float]) -> Dict[str, Any]:
    return E.select_from_data(tgt, n, E.candidates(t_shapes, h_shapes))


def pilot_cell(tgt: AdditiveTarget, L: int, scheme: str, **kw) -> Dict[str, Any]:
    return depth_pilot(tgt, L, scheme, **kw)


def extension_cell(tgt: AdditiveTarget, n: int) -> Dict[str, Any]:
    vals = {tag: E.e0_additive(E.edge_specs(tag, tgt), n, tgt)["rel_l2"] for tag in ("hetero",) + UNIFORM}
    best = min(vals[u] for u in UNIFORM)
    gap = math.log10(best / vals["hetero"]) if vals["hetero"] > 0 else float("inf")
    sp = E.edge_specs("hetero", tgt)
    try:
        import torch
        M, _, _ = E.design(sp, n, E.sample(tgt.d, 6000, E.SEED_FIT))
        ch = float(torch.linalg.cond(M))
    except (RuntimeError, ValueError):  # linalg failure -> cond = inf (diagnostic only)
        ch = float("inf")
    return {**vals, "best_uniform": best, "gap_orders": gap, "cond_hetero": ch}


def repro_cell(n: int, gamma: float, kappa: float) -> Dict[str, Any]:
    return {"repro_T": E.repro_err("T", gamma, n), "repro_H": E.repro_err("H", kappa, n)}


def scan_cell(tgt: AdditiveTarget, n: int, grid: Sequence[float], second: bool) -> Dict[str, Any]:
    rows = E.scan_uniform(tgt, n, grid)
    het = E.e0_additive(E.edge_specs("hetero", tgt), n, tgt)["rel_l2"]
    out = {"hetero": het, "best_name": rows[0][0], "best_value": rows[0][1],
           "gap_orders": math.log10(rows[0][1] / het) if het > 0 else float("inf"),
           "below_1e12": [nm for nm, v in rows if v < 1e-12], "variants_scanned": len(rows)}
    if second:
        out["second"] = [rows[1][0], rows[1][1]]
    return out


def spread_cell(tgt: AdditiveTarget, tag: str, n: int) -> Dict[str, Any]:
    vals = [E.e0_additive(E.edge_specs(tag, tgt), n, tgt, n_fit=nf, seed_fit=sd)["rel_l2"]
            for sd in (E.SEED_FIT, E.SEED_FIT + 1, E.SEED_FIT + 2) for nf in (3000, 6000, 12000)]
    return {"min": min(vals), "max": max(vals), "spread": max(vals) / min(vals), "n_variants": len(vals)}
