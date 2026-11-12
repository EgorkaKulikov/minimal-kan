"""Edges of one layer and the direct least-squares problem (former ``run_e12_hetero.py``,
``run_e12_revision.py``, ``run_e12_scan_all_n.py``), on ``minimal_kan.{basis,nn}``.

A one-layer network d -> 1 is sum_i sum_j c_ij omega_j^(i)(u_i): linear in the coefficients, so its best
approximation is a linear least-squares problem with the design [A_1 | ... | A_d].  The edges are
``minimal_kan.nn.EdgeSpec`` of one ``KANLayer`` (heterogeneous edges: one spec per input); the design blocks
are the edge bases of that layer.  Gate of an edge: construction with the admissibility checks of
``minimal_kan.basis.checks`` (Wronskian, degenerate steps; strict), finite values and partition of unity
<= 1e-11 on 40 n points (former Q1 threshold and density); a rejected edge is reported, never repaired.

Families: B = ``Poly``, T = ``LocalTrig(gamma)``, H = ``LocalHyp(kappa)`` (stable local frames).
A spec is (family, shape) with shape None for B.
"""
from __future__ import annotations

import functools
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from minimal_kan import basis as MB
from minimal_kan.nn import EdgeSpec, KANLayer

from ._targets import A_LEFT, B_RIGHT, DT, GAMMA_STAR, KAPPA_STAR, AdditiveTarget

Spec = Tuple[str, Optional[float]]
SEED_FIT, SEED_VAL, SEED_TEST = 20240101, 20240102, 20240103
POU_TOL = 1e-11
DENSE = 40
CONFIG_TAGS = ("hetero", "uni-T", "uni-H", "uni-B", "hetero-wrong", "hetero-TH")


def generating(fam: str, shape: Optional[float]) -> MB.GeneratingFunction:
    if fam == "B":
        return MB.Poly()
    if fam == "T":
        return MB.LocalTrig(float(shape))
    if fam == "H":
        return MB.LocalHyp(float(shape))
    raise ValueError(f"layers_e: unknown family {fam!r} (B, T, H)")


def oracle_shape(fam: str) -> Optional[float]:
    return {"B": None, "T": GAMMA_STAR, "H": KAPPA_STAR}[fam]


def edge_specs(tag: str, target: AdditiveTarget) -> List[Spec]:
    """Generating spaces of the edges for a configuration tag (former ``edge_specs``)."""
    d = target.d
    if tag == "hetero":                      # matched per coordinate; no oracle ('-') -> B
        return [((f, oracle_shape(f)) if f != "-" else ("B", None)) for f in target.oracle]
    if tag == "hetero-wrong":                # the same families, rolled against the components
        fams = [f if f != "-" else "B" for f in target.oracle]
        return [(f, oracle_shape(f)) for f in fams[1:] + fams[:1]]
    if tag == "hetero-TH":                   # forced different spaces, independent of the target
        pattern = [("T", GAMMA_STAR), ("H", KAPPA_STAR), ("B", None)]
        return [pattern[i % len(pattern)] for i in range(d)]
    if tag in ("uni-B", "uni-T", "uni-H"):
        f = tag.split("-")[1]
        return [(f, oracle_shape(f))] * d
    raise ValueError(f"layers_e: unknown configuration {tag!r}")


@functools.lru_cache(maxsize=512)
def _gate(fam: str, shape: Optional[float], n: int) -> Tuple[bool, Tuple[str, ...]]:
    try:
        layer = KANLayer(1, 1, EdgeSpec(generating(fam, shape), n=n, a=A_LEFT, b=B_RIGHT, check=True))
    except (ValueError, FloatingPointError, RuntimeError, ZeroDivisionError) as exc:
        return False, (f"construction: {type(exc).__name__}: {exc}",)
    with torch.no_grad():
        W = layer.basis_of(0, 0).dense(torch.linspace(A_LEFT, B_RIGHT, DENSE * n + 1, dtype=DT)[:-1])
    if not bool(torch.isfinite(W).all()):
        return False, ("non-finite basis values",)
    pou = float((W.sum(-1) - 1.0).abs().max())
    if pou > POU_TOL:
        return False, (f"partition of unity {pou:.3e} > {POU_TOL:g}",)
    return True, ()


def layer_of(specs: Sequence[Spec], n: int) -> KANLayer:
    """One layer d -> 1 with heterogeneous edges (one EdgeSpec per input; equal specs share a basis)."""
    gens: Dict[Spec, MB.GeneratingFunction] = {}
    edges = []
    for s in specs:
        if s not in gens:
            gens[s] = generating(*s)
        edges.append(EdgeSpec(gens[s], n=n, a=A_LEFT, b=B_RIGHT, check=False))
    return KANLayer(len(specs), 1, edges)


def design(specs: Sequence[Spec], n: int, u: Tensor) -> Tuple[Tensor, bool, int]:
    """Design [A_1 | ... | A_d] of the layer, whether every edge passed the gate, number of columns."""
    ok = all(_gate(f, s, n)[0] for f, s in specs)
    layer = layer_of(specs, n)
    with torch.no_grad():
        M = torch.cat([layer.basis_of(0, p).dense(u[:, p]) for p in range(len(specs))], dim=1)
    return M, ok, int(M.shape[1])


def sample(d: int, n_pts: int, seed: int) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n_pts, d, generator=g, dtype=DT) * (B_RIGHT - A_LEFT)) + A_LEFT


def e0_additive(specs: Sequence[Spec], n: int, target: AdditiveTarget, n_fit: int = 6000,
                n_eval: int = 20000, seed_fit: int = SEED_FIT, seed_eval: int = SEED_TEST) -> Dict[str, object]:
    """Relative L2 error of the best approximation by the layer (minimum-norm gelsd solution: the constant
    lies in every edge space, so the rank is d - 1 below the number of columns for every configuration)."""
    with torch.no_grad():
        u_fit = sample(target.d, n_fit, seed_fit)
        M, gate_ok, ncol = design(specs, n, u_fit)
        y = target(u_fit)
        c = torch.linalg.lstsq(M, y.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        u_ev = sample(target.d, n_eval, seed_eval)
        Mev, _, _ = design(specs, n, u_ev)
        yev = target(u_ev)
        rel = float(torch.linalg.vector_norm(Mev @ c - yev) / torch.linalg.vector_norm(yev))
        try:
            cond = float(torch.linalg.cond(M))
        except (RuntimeError, ValueError):  # linalg failure -> cond = inf (diagnostic only)
            cond = float("inf")
    return {"rel_l2": rel, "cond": cond, "n_coef": int(ncol), "gate_ok": bool(gate_ok)}


def candidates(t_shapes: Sequence[float], h_shapes: Sequence[float]) -> List[Spec]:
    return [("B", None)] + [("T", float(g)) for g in t_shapes] + [("H", float(k)) for k in h_shapes]


def select_from_data(target: AdditiveTarget, n: int, cands: Sequence[Spec], n_fit: int = 6000,
                     n_val: int = 6000, n_test: int = 20000) -> Dict[str, object]:
    """Exhaustive choice of the edge spaces (d = 2) by the validation error; the target structure is not used."""
    assert target.d == 2, "the exhaustive scan is defined for d = 2"
    u_fit, u_val = sample(2, n_fit, SEED_FIT), sample(2, n_val, SEED_VAL)
    y_fit, y_val = target(u_fit), target(u_val)
    best, best_val, scanned = None, float("inf"), 0
    with torch.no_grad():
        for s0 in cands:
            for s1 in cands:
                specs = [s0, s1]
                M, ok, _ = design(specs, n, u_fit)
                if not ok:
                    continue
                c = torch.linalg.lstsq(M, y_fit.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
                Mv, _, _ = design(specs, n, u_val)
                err = float(torch.linalg.vector_norm(Mv @ c - y_val) / torch.linalg.vector_norm(y_val))
                scanned += 1
                if err < best_val:
                    best_val, best = err, specs
    chosen = [(f, s) for f, s in best]
    test = e0_additive(chosen, n, target, n_fit=n_fit, n_eval=n_test)
    oracle = edge_specs("hetero", target)
    orc = e0_additive(oracle, n, target, n_fit=n_fit, n_eval=n_test)
    return {"chosen": [[f, s] for f, s in chosen], "oracle": [[f, s] for f, s in oracle],
            "match": chosen == oracle, "val_err": best_val, "test_rel_l2": test["rel_l2"],
            "oracle_rel_l2": orc["rel_l2"], "combinations_scanned": scanned}


def scan_uniform(target: AdditiveTarget, n: int, grid: Sequence[float]) -> List[Tuple[str, float]]:
    """Uniform edges T_g, H_k (g, k in grid) and B, sorted by the error (non-finite dropped)."""
    import math
    rows: List[Tuple[str, float]] = []
    for g in grid:
        rows.append((f"T_{g:g}", e0_additive([("T", g)] * target.d, n, target)["rel_l2"]))
    for k in grid:
        rows.append((f"H_{k:g}", e0_additive([("H", k)] * target.d, n, target)["rel_l2"]))
    rows.append(("B", e0_additive([("B", None)] * target.d, n, target)["rel_l2"]))
    rows = [r for r in rows if math.isfinite(r[1])]
    rows.sort(key=lambda r: r[1])
    return rows


def repro_err(fam: str, shape: Optional[float], n: int) -> float:
    """Reproduction residual of the generating function (former gate metric Q4):
    max_i max_t |sum_j [a_j]_i omega_j(t) - [phi(t - c_k)]_i| / max(1, max|phi_i|, max|a|) on 40 n points,
    with the local chain columns (a, c) of ``MinimalSplineBasis.chain_columns``."""
    B = layer_of([(fam, shape)], n).basis_of(0, 0)
    with torch.no_grad():
        td = torch.linspace(A_LEFT, B_RIGHT, DENSE * n + 1, dtype=DT)[:-1]
        A, c = B.chain_columns()
        k, vals = B.eval_sparse(td)
        Ak = A[k]                                       # (T, 3, 3)
        want = B.gen.phi(td - c[k], 0)                  # (T, 3)
        a_scale = float(A.abs().max())
        r = 0.0
        for i in range(3):
            got = (vals * Ak[:, :, i]).sum(-1)
            scale = max(1.0, float(want[:, i].abs().max()), a_scale)
            r = max(r, float((got - want[:, i]).abs().max()) / scale)
    return r
