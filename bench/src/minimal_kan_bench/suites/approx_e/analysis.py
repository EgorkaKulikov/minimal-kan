"""Analysis kind ``lsq-ceiling`` (former ``run_E0.py`` summary blocks): the matrix target x basis x n, the
diagonal check (matched pairs at machine precision, prediction L4), gains over the internal baseline and the
shape-parameter scan.

analysis.yaml:
    kind: lsq-ceiling
    baseline: B                     # label of the internal baseline (gain G = E(baseline) / E(variant))
    floor: 1.0e-13                  # machine-precision floor of the ratios (A10)
    diagonal: [[poly1d, B], ...]    # matched (target, label) pairs; verdict: all cells <= diag_tol
    diag_tol: 1.0e-12
    targets: [...], labels: [...]   # presentation order (former names / method labels)
    gamma0: 4.0, kappa0: 3.0        # matched shape parameters, copied into the result
Output keys mirror the former ``E0-matrix.json`` (``matrix``, ``gamma_scan``, ``gate_log``, ``diag_ok``) plus
``gains`` and ``summary``.  Targets appear under their former names (registered names without 'e:').
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

__all__ = ["analyse", "safe_ratio"]


def safe_ratio(num: float, den: float, floor: float = 1e-13) -> float:
    """Error ratio with the machine-precision floor (former ``common.safe_ratio``)."""
    if math.isnan(num) or math.isnan(den):
        return float("nan")
    return max(num, floor) / max(den, floor)


def _name(t: str) -> str:
    return t[2:] if t.startswith("e:") else t


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    base = spec.get("baseline", "B")
    floor = float(spec.get("floor", 1e-13))
    tol = float(spec.get("diag_tol", 1e-12))
    matrix: Dict[str, Dict[str, Any]] = {}
    scan: Dict[str, Dict[str, Any]] = {}
    gate_log: List[Dict[str, Any]] = []
    ns, targets, labels, n_err = set(), [], [], 0
    for r in records:
        if r.get("status") != "ok":
            n_err += 1
            continue
        fac, m, tgt = r.get("factors") or {}, dict(r["metrics"]), _name(r["target"])
        if "ratio" in fac:
            scan[f"{int(fac['n'])}|{float(fac['ratio'])}"] = {"gamma": m["gamma"], "rmse": m["rmse_test"],
                                                             "target": tgt}
            continue
        n, lab = int(fac["n"]), r["method"]
        v = {"rmse": m["rmse_test"], "gate": m["gate"]}
        if m["gate"]:
            v.update(linf=m["linf"], cond=m["cond"], n_basis=m["n_basis"])
        matrix[f"{tgt}|{lab}|{n}"] = v
        ns.add(n)
        if tgt not in targets:
            targets.append(tgt)
        if lab not in labels:
            labels.append(lab)
        if r.get("method_name") != "lsq-bspline-cubic":
            gate_log.append({"target": tgt, "label": lab, "n": n, "ok": bool(m["gate"]),
                             "reasons": list((r.get("node") or {}).get("gate_reasons", []))})
    ns_l = sorted(ns)
    targets = [t for t in spec.get("targets", []) if t in targets] + [t for t in targets
                                                                     if t not in spec.get("targets", [])]
    labels = [x for x in spec.get("labels", []) if x in labels] + [x for x in labels
                                                                   if x not in spec.get("labels", [])]
    gate_log.sort(key=lambda g: (targets.index(g["target"]), g["n"], labels.index(g["label"])))
    for k, v in scan.items():
        n = k.split("|")[0]
        b = matrix.get(f"{v.pop('target')}|{base}|{n}")
        v["gain"] = safe_ratio(b["rmse"], v["rmse"], floor) if b else None
    diag = [[t, lab] for t, lab in spec.get("diagonal", [])]
    diag_ok = all(matrix[f"{t}|{lab}|{n}"]["rmse"] <= tol for t, lab in diag for n in ns_l)
    gains: Dict[str, Dict[str, Any]] = {}
    for t in targets:
        for lab in labels:
            if lab == base:
                continue
            for n in ns_l:
                v, b = matrix.get(f"{t}|{lab}|{n}"), matrix.get(f"{t}|{base}|{n}")
                ok = v is not None and v["gate"] and b is not None
                gains.setdefault(t, {}).setdefault(lab, {})[str(n)] = (
                    safe_ratio(b["rmse"], v["rmse"], floor) if ok else None)
    n_rej = sum(1 for g in gate_log if not g["ok"])
    summary = [f"cells: {len(matrix)} matrix ({len(targets)} targets x {len(labels)} bases x {len(ns_l)} n), "
               f"{len(scan)} scan; gate rejections: {n_rej}",
               f"prediction L4 (diagonal <= {tol:g}): {'CONFIRMED' if diag_ok else 'NOT CONFIRMED'}"]
    consts = {k: spec[k] for k in ("gamma0", "kappa0") if k in spec}   # matched shape parameters (reported)
    return {"kind": "lsq-ceiling", **consts, "ns": ns_l, "targets": targets, "labels": labels, "baseline": base,
            "floor": floor, "matrix": matrix, "gamma_scan": scan, "gate_log": gate_log, "diagonal": diag,
            "diag_tol": tol, "diag_ok": diag_ok, "gains": gains, "n_records": len(records), "n_errors": n_err,
            "summary": summary}
