"""Analysis kind ``md-ceiling`` (former ``run_e5_multidim.py``, parts 1-5).

analysis.yaml:
    kind: md-ceiling
    baseline: B                          # internal baseline of the gain G = E(B) / E(matched)
    floor: 1.0e-13                       # machine-precision floor of the ratios (A10)
    matched_labels: {T: "T(g=4)*", H: "H(k=3)*", B: B}   # label of the matched variant of each family
    family_order: [T, H, B]              # first family with match level exact | approx is the matched one
    agree: [0.2, 5.0]                    # G(training) / G(ceiling) in this band -> same nature
    gain_min: 3.0                        # G(ceiling) <= gain_min -> no gain
    targets: [...], labels: [...]        # presentation order (former names / method labels)
Output ``results`` mirrors the former ``E5-multidim.json`` (per target: structure, amplitude, kind, ceiling,
matched, gain_ceiling, matched_label, train_L=<L>), plus ``separation`` (part 4), ``spread`` (part 5) and
``summary``.
"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List

from .analysis import safe_ratio

__all__ = ["analyse"]


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    base, floor = spec.get("baseline", "B"), float(spec.get("floor", 1e-13))
    mlab = dict(spec.get("matched_labels", {"T": "T(g=4)*", "H": "H(k=3)*", "B": "B"}))
    order = list(spec.get("family_order", ["T", "H", "B"]))
    lo, hi = (float(x) for x in spec.get("agree", (0.2, 5.0)))
    gmin = float(spec.get("gain_min", 3.0))
    ceil: Dict[str, Dict[str, float]] = {}
    train: Dict[str, Dict[int, Dict[str, Dict[int, float]]]] = {}
    node: Dict[str, Dict[str, Any]] = {}
    n_err = 0
    for r in records:
        if r.get("status") != "ok":
            n_err += 1
            continue
        fac, t = r.get("factors") or {}, r["target"][2:] if r["target"].startswith("e:") else r["target"]
        nd = r.get("node") or {}
        node.setdefault(t, {}).update({k: nd[k] for k in ("structure", "amplitude", "matched", "kind") if k in nd})
        if fac.get("part") == "ceiling":
            ceil.setdefault(t, {})[r["method"]] = r["metrics"]["rmse_test"]
        else:
            (train.setdefault(t, {}).setdefault(int(fac["L"]), {}).setdefault(r["method"], {})
             [int(r["seed"])]) = r["metrics"]["rmse_test"]
    tg = [x for x in spec.get("targets", []) if x in node] + [x for x in node if x not in spec.get("targets", [])]
    seen = {lab for c in ceil.values() for lab in c} | {lab for t in train.values() for L in t.values() for lab in L}
    labels = [x for x in spec.get("labels", []) if x in seen] + sorted(seen - set(spec.get("labels", [])))
    res: Dict[str, Dict[str, Any]] = {}
    sep: Dict[str, Dict[str, Any]] = {}
    spread: Dict[str, Dict[str, Any]] = {}
    for t in tg:
        nd, c = node[t], ceil.get(t, {})
        s: Dict[str, Any] = {"structure": nd["structure"], "amplitude": nd["amplitude"], "kind": nd.get("kind"),
                             "ceiling": {lab: c[lab] for lab in labels if lab in c}, "matched": nd["matched"]}
        fam = next((f for f in order if nd["matched"].get(f) in ("exact", "approx")), None)
        if fam is not None and base in c and mlab[fam] in c:
            lab = mlab[fam]
            s["gain_ceiling"] = safe_ratio(c[base], c[lab], floor)
            s["matched_label"] = lab
        for L in sorted(train.get(t, {})):
            tr = train[t][L]
            s[f"train_L={L}"] = {lab: [tr[lab][sd] for sd in sorted(tr[lab])] for lab in labels if lab in tr}
        res[t] = s
        tr1 = s.get("train_L=1")
        if "matched_label" in s and tr1:
            lab = s["matched_label"]
            g_tr = safe_ratio(statistics.median(tr1[base]), statistics.median(tr1[lab]), floor)
            g_ce = s["gain_ceiling"]
            agree = lo <= safe_ratio(g_tr, g_ce, floor) <= hi
            verdict = ("approximation" if agree and g_ce > gmin else "no gain" if g_ce <= gmin
                       else "divergence -> optimisation")
            sep[t] = {"label": lab, "gain_ceiling": g_ce, "gain_training": g_tr,
                      "train_over_ceiling": safe_ratio(statistics.median(tr1[lab]), s["ceiling"][lab], floor),
                      "verdict": verdict}
            for lb in (base, lab):
                v = sorted(tr1[lb])
                spread.setdefault(t, {})[lb] = {"min": v[0], "median": statistics.median(v), "max": v[-1],
                                                "max_over_min": v[-1] / max(v[0], 1e-16)}
    summary = [f"targets: {len(tg)}, labels: {len(labels)}, ceiling cells: {sum(len(c) for c in ceil.values())}, "
               f"training runs: {sum(len(v) for t in train.values() for L in t.values() for v in L.values())}"]
    summary += [f"{t}: {v['label']} G(ceiling) {v['gain_ceiling']:.3g}, G(training) {v['gain_training']:.3g} "
                f"-> {v['verdict']}" for t, v in sep.items()]
    return {"kind": "md-ceiling", "baseline": base, "floor": floor, "targets": tg, "labels": labels,
            "results": res, "separation": sep, "spread": spread, "n_records": len(records), "n_errors": n_err,
            "summary": summary}
