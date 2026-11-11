"""Analysis kind ``identity-depth`` (former E5b: the printed parts of ``run_e5b_identity.py`` and
``run_e5b_depth.py``).

analysis.yaml:
    kind: identity-depth
    gammas: [2, 4, 6, 8, 12]       kappas: [1.5, 3, 4.5]       ns: [5, 10, 20, 40, 80, 160]
    tiny: 1.0e-13                  # values <= tiny are left out of the log-log slopes and of C (former rule)
    eps_levels: [1.0e-3, 1.0e-4, 1.0e-5]   practical: {T: [4, 8], H: [3]}
    baseline: B   depths: [1, 2, 3, 4]   labels: [B, "T(g=4)*", "H(k=3)*"]   targets: [...]
    floor: 1.0e-13                 # floor of the gain G = E(B) / E(variant) (A10)
    trend: 1.5                     # G(L=4) < G(L=1) / trend -> decreasing, > G(L=1) * trend -> increasing
Output: ``identity`` {T, H: {param: {n: eps}}, B, cubic: {n: eps}, order_h, exponent_gamma, exponent_kappa,
C (table and min/max/mean/spread), practical}; ``depth`` = the former E5b-depth.json (target|mode -> label ->
medians over L); ``gain`` (target|mode -> label -> G per L, trend); ``summary``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

from .analysis import safe_ratio

__all__ = ["analyse", "slope"]


def slope(xs, ys, tiny: float = 1e-13) -> float:
    """Least-squares slope of log y over log x (former ``_slope``: points with y <= tiny or NaN dropped)."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if y is not None and y > tiny and not math.isnan(y)]
    if len(pts) < 2:
        return float("nan")
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den > 0 else float("nan")


def _identity(recs: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    tiny = float(spec.get("tiny", 1e-13))
    ns = [int(x) for x in spec.get("ns", [5, 10, 20, 40, 80, 160])]
    gs = [float(x) for x in spec.get("gammas", [2, 4, 6, 8, 12])]
    ks = [float(x) for x in spec.get("kappas", [1.5, 3, 4.5])]
    T: Dict[float, Dict[int, float]] = {}
    H: Dict[float, Dict[int, float]] = {}
    plain: Dict[str, Dict[int, float]] = {"B": {}, "cubic": {}}
    for r in recs:
        n, v, nd = int(r["factors"]["n"]), r["metrics"]["eps_rel"], r.get("node") or {}
        fam = nd.get("family")
        if fam == "T":
            T.setdefault(float(nd["shape"]), {})[n] = v
        elif fam == "H":
            H.setdefault(float(nd["shape"]), {})[n] = v
        else:
            plain[fam][n] = v
    out: Dict[str, Any] = {"ns": ns, "gammas": gs, "kappas": ks,
                           "T": {f"{g:g}": {str(n): T[g][n] for n in ns} for g in gs if g in T},
                           "H": {f"{k:g}": {str(n): H[k][n] for n in ns} for k in ks if k in H},
                           "B": {str(n): plain["B"][n] for n in ns if n in plain["B"]},
                           "cubic": {str(n): plain["cubic"][n] for n in ns if n in plain["cubic"]}}
    hs = [2.0 / n for n in ns]
    out["order_h"] = {"T": {f"{g:g}": slope(hs, [T[g][n] for n in ns], tiny) for g in gs if g in T},
                      "H": {f"{k:g}": slope(hs, [H[k][n] for n in ns], tiny) for k in ks if k in H}}
    out["exponent_gamma"] = {str(n): slope(gs, [T[g][n] for g in gs], tiny) for n in ns}
    out["exponent_kappa"] = {str(n): slope(ks, [H[k][n] for k in ks], tiny) for n in ns}
    ctab, vals = {}, []
    for n in ns:
        row = {}
        for g in gs:
            v = T[g][n]
            c = v / (g * g * (2.0 / n) ** 3) if v > tiny else float("nan")
            if not math.isnan(c):
                vals.append(c)
            row[f"{g:g}"] = c
        ctab[str(n)] = row
    out["C"] = {"table": ctab, "min": min(vals), "max": max(vals), "mean": sum(vals) / len(vals),
                "spread_pct": (max(vals) / min(vals) - 1) * 100}
    prac = spec.get("practical", {"T": [4.0, 8.0], "H": [3.0]})
    pr: Dict[str, Dict[str, Any]] = {}
    for eps in spec.get("eps_levels", [1e-3, 1e-4, 1e-5]):
        row = {}
        for fam, tab in (("T", T), ("H", H)):
            for q in prac.get(fam, []):
                row[f"{fam}|{float(q):g}"] = next((n for n in ns if tab[float(q)][n] <= float(eps)), None)
        pr[f"{float(eps):.0e}"] = row
    out["practical"] = pr
    return out


def _depth(recs: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    depths = [int(x) for x in spec.get("depths", [1, 2, 3, 4])]
    labels = list(spec.get("labels", ["B", "T(g=4)*", "H(k=3)*"]))
    targets = list(spec.get("targets", []))
    modes = list(spec.get("modes", ["nobase", "base"]))
    base, floor, tr = spec.get("baseline", "B"), float(spec.get("floor", 1e-13)), float(spec.get("trend", 1.5))
    v: Dict[str, Dict[str, Dict[int, float]]] = {}
    for r in recs:
        f = r["factors"]
        t = r["target"][2:] if r["target"].startswith("e:") else r["target"]
        v.setdefault(f"{t}|{f['mode']}", {}).setdefault(r["method"], {})[int(f["L"])] = r["metrics"]["rmse_test"]
    keys = [f"{t}|{m}" for m in modes for t in targets if f"{t}|{m}" in v]   # former order: mode, then target
    keys += sorted(k for k in v if k not in keys)
    store = {k: {lab: [v[k][lab][L] for L in depths] for lab in labels if lab in v[k]} for k in keys}
    gain: Dict[str, Dict[str, Any]] = {}
    for k, per in store.items():
        if base not in per:
            continue
        for lab, row in per.items():
            if lab == base:
                continue
            gs = [safe_ratio(per[base][i], row[i], floor) for i in range(len(depths))]
            trend = ("decreasing" if gs[-1] < gs[0] / tr else "increasing" if gs[-1] > gs[0] * tr else "const")
            gain.setdefault(k, {})[lab] = {"G": gs, "trend": trend}
    return {"depths": depths, "store": store, "gain": gain}


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    ok = [r for r in records if r.get("status") == "ok"]
    idr = [r for r in ok if (r.get("factors") or {}).get("part") == "identity"]
    dpr = [r for r in ok if (r.get("factors") or {}).get("part") == "depth"]
    res: Dict[str, Any] = {"kind": "identity-depth", "n_records": len(records),
                           "n_errors": len(records) - len(ok)}
    summary: List[str] = []
    if idr:
        ident = _identity(idr, spec)
        res["identity"] = ident
        oh = ident["order_h"]
        summary.append("identity: order in h " + ", ".join(f"T{g} {x:.3f}" for g, x in oh["T"].items()) + "; "
                       + ", ".join(f"H{k} {x:.3f}" for k, x in oh["H"].items()))
        summary.append(f"identity: C = eps/(gamma^2 h^3) min {ident['C']['min']:.4f} max {ident['C']['max']:.4f}")
    if dpr:
        d = _depth(dpr, spec)
        res["depth"], res["gain"], res["depths"] = d["store"], d["gain"], d["depths"]
        for k, per in d["gain"].items():
            for lab, g in per.items():
                summary.append(f"depth {k} {lab}: G " + " ".join(f"{x:.3g}" for x in g["G"]) + f" -> {g['trend']}")
    res["summary"] = summary
    return res
