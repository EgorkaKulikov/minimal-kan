"""Plan of the edge-evaluation-cost study (former T-ML-12c ``plan12c.py``, ``compute12c.py`` helpers).

Cells come from the stored analysis of ``experiments/param-efficiency`` (keys ``cond2_nz|<target>|<method>|<eps>``,
node = P_eps of the method); the phi_hat family of a cell is the modal family over seeds of the ``chosen``
records at the cell's node in the param-efficiency raw file (p2, M3).  Blocks (p3, L1): a CELL block holds
phi_hat and every rival of one (target, eps) at their own K; a CURVE block holds all methods at one (K, d_in).
Pure functions of the two files; the same code builds the plan record and the timing cells.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from ...lsq import configs as LC
from ...lsq import targets as LT
from ...lsq.sweep import GRID_1D

PREFIX = "cond2_nz|"
GLOBAL = ("cheb", "fourier", "fourier_per", "rbf")
CURVE_METHODS = ("phi_hat", "phi_hat_lib", "bspl2_s", "bspl3_s", "bspl3_effkan", "cheb_loop",
                 "cheb_vec", "fourier", "rbf")
CELL_MAP = {"phi_hat": [], "bspl3": ["bspl3_s"], "cheb": ["cheb_loop", "cheb_vec"],
            "fourier": ["fourier"], "fourier_per": ["fourier"], "rbf": ["rbf"], "B": []}
CELL_RIVALS = ("cheb", "fourier", "fourier_per", "rbf", "bspl3")
DEFAULT_SHAPE = {"B": {}, "T": dict(gamma=3.0), "H": dict(p=2.0, q=2.0),
                 "EP": dict(l1=-1.0, l2=-3.0), "ET": dict(mu=1.0, gamma=3.0)}
TRANSC = {"B": 0, "T": 2, "H": 2, "EP": 2, "ET": 4}   # transcendental calls per input


def parse_chosen(desc: str) -> Tuple[str, Dict[str, float]]:
    """'ms[family=EP,l1=-1,l2=-3][-1,1]' -> ('EP', {'l1': -1.0, 'l2': -3.0})."""
    m = re.match(r"ms\[(.*?)\]", desc)
    if not m:
        raise ValueError(f"not a phi_hat description: {desc!r}")
    kv = dict(p.split("=", 1) for p in m.group(1).split(",") if "=" in p)
    fam = kv.pop("family")
    return fam, {k: float(v) for k, v in kv.items() if k in ("gamma", "p", "q", "l1", "l2", "mu")}


def modal_family(chosen_lists: List[List[str]]) -> Tuple[str, Dict[str, float]]:
    """Modal family over seeds (ties -> alphabetical); shape = first seed with that family; for d_in = 2
    the cost class of a seed is its most transcendental coordinate (p2, M3)."""
    fams = [max((parse_chosen(c) for c in ch), key=lambda f: TRANSC[f[0]]) for ch in chosen_lists]
    cnt = Counter(f for f, _ in fams)
    top = max(cnt.values())
    fam = sorted(f for f, c in cnt.items() if c == top)[0]
    return fam, next(s for f, s in fams if f == fam)


def k_per_edge(method: str, P: int, dim: int) -> Optional[int]:
    return LC.K_for_budget(method, P, dim)


def cells(analysis: Dict) -> List[Dict]:
    out = []
    for key, c in analysis["cells"].items():
        if not key.startswith(PREFIX) or c.get("node") is None:
            continue
        _, t, m, eps = key.split("|")
        out.append({"target": t, "method": m, "eps": float(eps), "node": int(c["node"]), "dim": LT.get(t).dim})
    return out


def families(raw_rows) -> Dict[Tuple[str, int], List[List[str]]]:
    fam = defaultdict(list)
    for r in raw_rows:
        if r.get("method") == "phi_hat" and r.get("status") == "ok" and r.get("chosen"):
            fam[(r["target"], int(r["P_budget"]))].append(r["chosen"])
    return fam


def layer_key(m, fam, shape, K) -> str:
    return json.dumps([m, fam, shape, K], sort_keys=True)


def plan_digest(plan: Dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode("utf-8")).hexdigest()


def attempt_block(blocks: List[Dict], row: Dict, run: str) -> Dict:
    """Require an attempt to describe the planned block and the exact layer measured."""
    bi = row.get("block")
    if not isinstance(bi, int) or not 0 <= bi < len(blocks):
        raise ValueError(f"T-ML-12c run {run!r}: unknown timing block {bi!r}")
    block = blocks[bi]
    key = layer_key(row["method"], row["family"], row["shape"], row["K"])
    roles = block["roles"].get(key)
    if (any(row[k] != block[k] for k in ("kind", "target", "eps", "d_in"))
            or roles is None or sorted(row["roles"]) != roles):
        raise ValueError(f"T-ML-12c run {run!r}: timing block {bi}, layer {key} does not match its plan")
    return block


def plan_p3(analysis: Dict, raw_rows, curve_Ks=None) -> List[Dict]:
    """Blocks of protocol T-ML-12c-p3 (L1), cell blocks first (class C at 1e-5, class C at 1e-3, other
    targets), then curve blocks (one (K, d_in), all CURVE_METHODS); identical layers timed once.  Layers
    are tuples (method, family, shape, K); ``roles`` maps the layer key to its roles (p4 m2)."""
    fams = families(raw_rows)
    by = {(c["target"], c["method"], c["eps"]): c for c in cells(analysis)}
    cell_blocks = []
    for t, e in sorted({(t, e) for (t, m, e) in by}):
        cp = by.get((t, "phi_hat", e))
        rivals = [b for b in CELL_RIVALS if (t, b, e) in by]
        if cp is None or not rivals:
            continue
        d = cp["dim"]
        Kp = k_per_edge("phi_hat", cp["node"], d)
        ch = fams.get((t, cp["node"]))
        fam, shape = modal_family(ch) if ch else ("T", None)
        ph = ("phi_hat", fam, json.dumps(shape, sort_keys=True) if shape else "", Kp)
        roles = defaultdict(list)
        roles[ph].append("phi_hat")
        roles[("bspl2_s", None, "", Kp)].append("bspl2_desc")
        for b in rivals:
            Kb = k_per_edge(b, by[(t, b, e)]["node"], d)
            for m in CELL_MAP[b]:
                roles[(m, None, "", Kb)].append(b)
        cell_blocks.append({"kind": "cell", "target": t, "eps": e, "d_in": d, "K": Kp,
                            "roles": {layer_key(m, f, json.loads(s) if s else None, K): sorted(r)
                                      for (m, f, s, K), r in roles.items()},
                            "layers": [(m, f, json.loads(s) if s else None, K) for m, f, s, K in sorted(
                                roles, key=lambda z: (z[0], z[1] or "", z[2], z[3]))]})
    cell_blocks.sort(key=lambda b: (not b["target"].startswith("c_"), b["eps"] > 1e-4, b["target"]))
    curve_blocks = []
    for d in (1, 2):
        for K in (curve_Ks or list(GRID_1D)):
            fam = {m: ("T" if m.startswith("phi_hat") else None) for m in CURVE_METHODS}
            curve_blocks.append({"kind": "curve", "target": None, "eps": None, "d_in": d, "K": K,
                                 "layers": [(m, fam[m], None, K) for m in CURVE_METHODS],
                                 "roles": {layer_key(m, fam[m], None, K): ["curve"] for m in CURVE_METHODS}})
    return cell_blocks + curve_blocks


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
    o = ops_per_input(method, K, family)
    loc = method.startswith(("phi_hat", "bspl2_s", "bspl3_s"))
    vals = o["stored"] * (2 if loc else 1)
    return {"values": vals, "bytes": vals * prec_bytes + (8 * o["stored"] if loc else 0.0)}
