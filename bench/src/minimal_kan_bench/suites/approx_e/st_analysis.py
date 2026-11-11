"""Analysis kind ``structure-classes`` (former ``run_e16_structure.py`` parts 0-4 and ``run_e16_l2_seeds.py``).

analysis.yaml:
    kind: structure-classes
    labels: [...]                  # variant order (former LABELS)
    targets: [...], targets_L2: [...]   # former target names, presentation order
    reference_ceiling: {target: {label: value}}   # E5 ceilings re-checked by part 2 (former REFERENCE_CEILING)
    recheck_tol_pct: 5.0           # |deviation| above this -> listed in deviations
    machine_floor: 1.0e-13         # both values below -> 'both at the machine floor', deviation 0
    floor: 1.0e-13                 # floor of the error ratios (former safe_ratio, A10)
Output: ``structure`` mirrors ``data`` of the former E16-structure.json (per target: d, structure, formula,
amplitude, kind, ceiling, ceiling_linf, cond, matched, train_L=<L>, train_L=<L>_median, spread; ``_recheck``),
``l2_seeds`` mirrors ``data`` of the former E16-l2-seeds.json (per target and label: median, min, max, q1, q3,
spread_within, iqr_ratio, values; ``_summary``), and ``summary``.
"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List

from .analysis import safe_ratio

__all__ = ["analyse", "stats_of"]


def stats_of(vals: List[float], floor: float = 1e-13) -> Dict[str, Any]:
    """Median, min, max, quartiles (inclusive) and spreads of one variant (former ``stats_of``)."""
    v = sorted(vals)
    q1, _, q3 = statistics.quantiles(v, n=4, method="inclusive")
    return {"median": statistics.median(v), "min": v[0], "max": v[-1], "q1": q1, "q3": q3,
            "spread_within": safe_ratio(v[-1], v[0], floor), "iqr_ratio": safe_ratio(q3, q1, floor), "values": v}


def _name(r: Dict[str, Any]) -> str:
    nd = r.get("node") or {}
    return nd.get("name") or (r["target"][2:] if r["target"].startswith("e:") else r["target"])


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    floor = float(spec.get("floor", 1e-13))
    mfloor = float(spec.get("machine_floor", 1e-13))
    tol = float(spec.get("recheck_tol_pct", 5.0))
    ceil: Dict[str, Dict[str, Dict[str, float]]] = {}
    train: Dict[str, Dict[int, Dict[str, Dict[int, float]]]] = {}
    s10: Dict[str, Dict[str, List[float]]] = {}
    node: Dict[str, Dict[str, Any]] = {}
    n_err = 0
    for r in records:
        if r.get("status") != "ok":
            n_err += 1
            continue
        fac, t, nd, m = r.get("factors") or {}, _name(r), r.get("node") or {}, r["metrics"]
        node.setdefault(t, {}).update({k: nd[k] for k in ("d", "structure", "formula", "amplitude", "matched",
                                                          "kind") if k in nd})
        if fac.get("part") == "ceiling":
            ceil.setdefault(t, {})[r["method"]] = {"rmse": m["rmse_test"], "linf": m.get("linf"),
                                                   "cond": m.get("cond")}
        elif fac.get("part") == "train":
            (train.setdefault(t, {}).setdefault(int(fac["L"]), {}).setdefault(r["method"], {})
             [int(r["seed"])]) = m["rmse_test"]
        elif fac.get("part") == "seeds10":
            s10.setdefault(t, {})[r["method"]] = list(m["values"])
    order = list(spec.get("targets", []))
    tg = [x for x in order if x in node] + [x for x in node if x not in order]
    labels = list(spec.get("labels", []))
    struct: Dict[str, Any] = {}
    for t in tg:
        nd, c = node[t], ceil.get(t, {})
        labs = [lb for lb in labels if lb in c] + sorted(set(c) - set(labels))
        s: Dict[str, Any] = {"d": nd.get("d"), "structure": nd.get("structure"), "formula": nd.get("formula"),
                             "amplitude": nd.get("amplitude"), "kind": nd.get("kind"),
                             "ceiling": {lb: c[lb]["rmse"] for lb in labs},
                             "ceiling_linf": {lb: c[lb]["linf"] for lb in labs},
                             "cond": {lb: c[lb]["cond"] for lb in labs}, "matched": nd.get("matched")}
        for L in sorted(train.get(t, {})):
            tr = train[t][L]
            tl = [lb for lb in labels if lb in tr] + sorted(set(tr) - set(labels))
            s[f"train_L={L}"] = {lb: [tr[lb][sd] for sd in sorted(tr[lb])] for lb in tl}
            s[f"train_L={L}_median"] = {lb: statistics.median(v) for lb, v in s[f"train_L={L}"].items()}
        row = []
        for key in ("ceiling", "train_L=1_median", "train_L=2_median"):
            v = s.get(key)
            if not v:
                row.append(None)
                continue
            vals = [v[lb] for lb in labels]
            row.append(safe_ratio(max(vals), min(vals), floor))
        s["spread"] = {"ceiling": row[0], "train_L1": row[1], "train_L2": row[2]}
        struct[t] = s
    max_dev, devs = 0.0, []
    for t, ref in (spec.get("reference_ceiling") or {}).items():
        if t not in struct:
            continue
        for lb, old in ref.items():
            new = struct[t]["ceiling"][lb]
            dev = 0.0 if max(new, old) < mfloor else 100.0 * (new - old) / old
            max_dev = max(max_dev, abs(dev))
            if abs(dev) > tol:
                devs.append([t, lb, new, old, dev])
    struct["_recheck"] = {"max_abs_dev_pct": max_dev, "deviations": devs}
    l2: Dict[str, Any] = {}
    n_indist = 0
    for t in [x for x in spec.get("targets_L2", []) if x in s10] + [x for x in s10 if x not in
                                                                     spec.get("targets_L2", [])]:
        rec = {lb: stats_of(s10[t][lb], floor) for lb in labels if lb in s10[t]}
        meds = [rec[lb]["median"] for lb in labels]
        between = safe_ratio(max(meds), min(meds), floor)
        within = max(rec[lb]["spread_within"] for lb in labels)
        rec["_summary"] = {"spread_between_medians": between, "max_spread_within": within,
                           "distinguishable": bool(between > within)}
        n_indist += not rec["_summary"]["distinguishable"]
        l2[t] = rec
    summary = [f"targets: {len(tg)}, ceiling cells: {sum(len(c) for c in ceil.values())}, training runs: "
               f"{sum(len(v) for t in train.values() for L in t.values() for v in L.values())}, "
               f"10-seed cells: {sum(len(v) for v in s10.values())}",
               f"re-check of the E5 ceilings: max |deviation| {max_dev:.2f} %, {len(devs)} above {tol:g} %"]
    summary += [f"{t}: between {v['_summary']['spread_between_medians']:.2f}, within "
                f"{v['_summary']['max_spread_within']:.2f} -> "
                f"{'distinguishable' if v['_summary']['distinguishable'] else 'indistinguishable'}"
                for t, v in l2.items()]
    if l2:
        summary.append(f"indistinguishable at L = 2 on {n_indist} of {len(l2)} targets")
    return {"kind": "structure-classes", "floor": floor, "labels": labels, "targets": tg, "structure": struct,
            "l2_seeds": l2, "n_records": len(records), "n_errors": n_err, "summary": summary}
