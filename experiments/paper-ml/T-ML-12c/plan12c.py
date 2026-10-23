"""Which (K, d_in, method, family) to time in T-ML-12c-p2 (read from T-ML-12 L outputs).

Cells come from full-analysis.json (stub: pilot-analysis.json): keys 'cond2_nz|<target>|<method>|<eps>'
(p2, M4: only this prefix; target dimension from targets12.get(t).dim). The phi_hat family of a cell is
the modal family over seeds of the 'chosen' records at the cell's node (p2, M3), read from full.jsonl.
Every method is also timed on the whole GRID (t(K) curves, crossover K*, p2 M6), with the family T for
phi_hat on the curve nodes (declared; the family enters only through the number of transcendental calls).
"""
import json, math, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
L_DIR = os.path.join(HERE, "..", "T-ML-12", "raw", "L")
PREFIX = "cond2_nz|"
CURVE_METHODS = ("phi_hat", "phi_hat_lib", "bspl2_s", "bspl3_s", "bspl3_effkan", "cheb_loop",
                 "cheb_vec", "fourier", "rbf")
CELL_MAP = {"phi_hat": [], "bspl3": ["bspl3_s"], "cheb": ["cheb_loop", "cheb_vec"],
            "fourier": ["fourier"], "fourier_per": ["fourier"], "rbf": ["rbf"], "B": []}


def cells(stub):
    from minimal_kan.bench.grant_bench import targets12 as T
    res = json.load(open(os.path.join(L_DIR, "pilot-analysis.json" if stub else "full-analysis.json")))
    out = []
    prefixes = (PREFIX, "cond2|") if stub else (PREFIX,)   # pre-r11 pilot used 'cond2|' (stub only)
    for key, c in res["cells"].items():
        if not key.startswith(prefixes):
            continue
        _, t, m, eps = key.split("|")
        dim = T.get(t).dim
        node = c.get("node")
        if node is None and stub and c.get("median") is not None and math.isfinite(c["median"]):
            from minimal_kan.bench.grant_bench.modeL12 import node_at_or_above   # pre-r11 pilot has no 'node' (stub only)
            node = node_at_or_above(c["median"], dim)
        if node is None:
            continue
        out.append({"target": t, "method": m, "eps": float(eps), "node": int(node), "dim": dim})
    return out


def families(stub):
    """{(target, node): [chosen lists of phi_hat over seeds]}."""
    path = os.path.join(L_DIR, "pilot.jsonl" if stub else "full.jsonl")
    fam = defaultdict(list)
    if not os.path.exists(path):
        return fam
    for line in open(path):
        r = json.loads(line)
        if r.get("method") == "phi_hat" and r.get("status") == "ok" and r.get("chosen"):
            fam[(r["target"], int(r["P_budget"]))].append(r["chosen"])
    return fam


def k_per_edge(method, P, dim):
    """Columns per edge at the parameter budget P, exactly as T-ML-12 (modeL12_cfg.K_for_budget)."""
    from minimal_kan.bench.grant_bench import modeL12_cfg as C
    return C.K_for_budget(method, P, dim)


def plan(stub, curve_Ks=None):
    import compute12c as CC
    from minimal_kan.bench.grant_bench import modeL12 as ML
    fams = families(stub)
    need = defaultdict(set)                      # (K per edge, d_in) -> {(method, family, shape)}
    for c in cells(stub):
        P, d = c["node"], c["dim"]
        K = k_per_edge(c["method"], P, d) if c["method"] in ("phi_hat", "bspl3", "cheb", "fourier",
                                                              "fourier_per", "rbf") else None
        if K is None:
            continue
        if c["method"] == "phi_hat":
            ch = fams.get((c["target"], P))
            fam, shape = CC.modal_family(ch) if ch else ("T", None)
            need[(K, d)].add(("phi_hat", fam, json.dumps(shape, sort_keys=True) if shape else ""))
        for m in CELL_MAP.get(c["method"], []):
            need[(K, d)].add((m, None, ""))
    for d in (1, 2):
        for K in (curve_Ks or [P for P in ML.GRID_1D]):
            for m in CURVE_METHODS:
                need[(K, d)].add((m, "T" if m.startswith("phi_hat") else None, ""))
    blocks = []
    for (K, d), ms in sorted(need.items()):
        blocks.append({"K": K, "d_in": d,
                       "methods": [(m, f, json.loads(s) if s else None) for m, f, s in sorted(
                           ms, key=lambda z: (z[0], z[1] or "", z[2]))]})
    return blocks


CELL_RIVALS = ("cheb", "fourier", "fourier_per", "rbf", "bspl3")   # p3 L1: a cell block needs one of them


def layer_key(m, fam, shape, K):
    """Same key as time12c.lkey (roles of a layer in a block are stored under it, p4 m2)."""
    return json.dumps([m, fam, shape, K], sort_keys=True)


def plan_p3(stub, curve_Ks=None):
    """Blocks of protocol T-ML-12c-p3 (L1): cell blocks first, then curve blocks.

    Cell block = one (target, eps) where phi_hat and at least one rival in CELL_RIVALS reached eps; it holds
    phi_hat at K_phi (modal family, M3), every reached global base at its own K (cheb: both implementations,
    fourier_per: the fourier timing at its own K), bspl3_s at its own K (HC-B) and bspl2_s at K_phi
    (descriptive). Identical (method, family, shape, K) layers are timed once. Order: class C at 1e-5,
    class C at 1e-3, other targets (1e-5 then 1e-3); then curve blocks (one (K, d_in), all CURVE_METHODS).
    Layers are tuples (method, family, shape, K).
    """
    import compute12c as CC
    from minimal_kan.bench.grant_bench import modeL12 as ML
    fams = families(stub)
    by = {(c["target"], c["method"], c["eps"]): c for c in cells(stub)}
    keys = sorted({(t, e) for (t, m, e) in by})
    cell_blocks = []
    for t, e in keys:
        cp = by.get((t, "phi_hat", e))
        rivals = [b for b in CELL_RIVALS if (t, b, e) in by]
        if cp is None or not rivals:
            continue
        d = cp["dim"]
        Kp = k_per_edge("phi_hat", cp["node"], d)
        ch = fams.get((t, cp["node"]))
        fam, shape = CC.modal_family(ch) if ch else ("T", None)
        ph = ("phi_hat", fam, json.dumps(shape, sort_keys=True) if shape else "", Kp)
        roles = defaultdict(list)                    # p4 m2: roles of every (deduplicated) layer
        roles[ph].append("phi_hat")
        roles[("bspl2_s", None, "", Kp)].append("bspl2_desc")
        for b in rivals:
            Kb = k_per_edge(b, by[(t, b, e)]["node"], d)
            for m in CELL_MAP[b]:
                roles[(m, None, "", Kb)].append(b)
        lay = set(roles)
        cell_blocks.append({"kind": "cell", "target": t, "eps": e, "d_in": d, "K": Kp,
                            "roles": {layer_key(m, f, json.loads(s) if s else None, K): sorted(r)
                                      for (m, f, s, K), r in roles.items()},
                            "layers": [(m, f, json.loads(s) if s else None, K) for m, f, s, K in sorted(
                                lay, key=lambda z: (z[0], z[1] or "", z[2], z[3]))]})
    cell_blocks.sort(key=lambda b: (not b["target"].startswith("c_"), b["eps"] > 1e-4, b["target"]))
    curve_blocks = []
    for d in (1, 2):
        for K in (curve_Ks or [P for P in ML.GRID_1D]):
            curve_blocks.append({"kind": "curve", "target": None, "eps": None, "d_in": d, "K": K,
                                 "layers": [(m, "T" if m.startswith("phi_hat") else None, None, K)
                                            for m in CURVE_METHODS],
                                 "roles": {layer_key(m, "T" if m.startswith("phi_hat") else None, None, K):
                                           ["curve"] for m in CURVE_METHODS}})
    return cell_blocks + curve_blocks


if __name__ == "__main__":
    bl = plan_p3("--stub" in sys.argv)
    nc = sum(1 for b in bl if b["kind"] == "cell")
    print(len(bl), "blocks per mode (p3:", nc, "cell,", len(bl) - nc, "curve);",
          sum(len(b["layers"]) for b in bl), "layer timings per mode")
