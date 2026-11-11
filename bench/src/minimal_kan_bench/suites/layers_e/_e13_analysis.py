"""Analysis kind ``direct-vs-grad`` (former E13): records -> the former raw structures (E13-direct.json
without timing re-measurement, E13-matched.json), the speed-up of the direct solve and the criteria of the plan.

Result keys: E13_direct ({direct, grad, checks} as in E13-direct.json), E13_matched ({direct, grad} as in
E13-matched.json), speedup (per row: cheapest training run within (1 + thr) x the direct RMSE, time / direct
time, for every threshold; the truly matched rows, where no run gets there, take the largest Adam budget),
verdicts (H-A ... H-D), summary.  analysis.yaml keys: main_order (labels of the main run in the former order),
thresholds, table_threshold, table_rows ([label, first line, second line] of tab:e13-direct).
"""
from __future__ import annotations

from typing import Any, Dict, List

OPT_ORDER = {"adam": 0, "lbfgs": 1}
D_KEYS = ("family", "n", "n_coef", "rmse", "sec_median", "sec_spread", "cond", "target", "label")
G_KEYS = ("family", "n", "opt", "epochs", "n_coef", "rmse", "sec", "target", "label")


def _by(records: List[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    return [r for r in records if r.get("status") == "ok" and r.get("method_name") == name]


def _row(r: Dict[str, Any], keys) -> Dict[str, Any]:
    f, m, nd = r["factors"], r["metrics"], r.get("node") or {}
    src = {**m, "family": nd.get("family"), "label": nd.get("label"), "target": r["target"][4:],
           "n": int(f["n"]), "opt": f.get("opt"), "epochs": int(f["epochs"]) if "epochs" in f else None}
    return {k: src[k] for k in keys if k in src}


def _speedup(direct: Dict[str, Any], grads: List[Dict[str, Any]], thr: float):
    ok = [g for g in grads if g["rmse"] <= (1.0 + thr) * direct["rmse"]]
    return (min(g["sec"] for g in ok) / direct["sec_median"]) if ok else None


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    order = list(spec.get("main_order", []))
    thrs = [float(t) for t in spec.get("thresholds", (0.01, 0.05, 0.10))]
    out: Dict[str, Any] = {"kind": "direct-vs-grad"}
    run = lambda r: r["factors"]["run"]                              # noqa: E731
    li = lambda r: order.index(r["node"]["label"]) if r["node"]["label"] in order else len(order)  # noqa: E731
    dm = sorted([r for r in _by(records, "e13-direct") if run(r) == "main"], key=lambda r: (li(r), r["factors"]["n"]))
    gm = sorted([r for r in _by(records, "e13-grad") if run(r) == "main"],
                key=lambda r: (li(r), r["factors"]["n"], OPT_ORDER[r["factors"]["opt"]], r["factors"]["epochs"]))
    checks: Dict[str, Any] = {}
    for r in sorted(_by(records, "e13-linearity"), key=lambda r: r["factors"]["L"]):
        checks[f"L{r['factors']['L']}_scale_ratio"] = r["metrics"]["scale_ratio"]
        checks[f"L{r['factors']['L']}_scale_dev"] = r["metrics"]["scale_dev"]
    direct = [_row(r, D_KEYS) for r in dm]
    for r in sorted(_by(records, "e13-residual"), key=lambda r: r["factors"]["n"]):
        n = int(r["factors"]["n"])
        base = [d for d in direct if d["label"] == spec.get("residual_label", "matched") and d["n"] == n]
        checks[f"resid_n{n}"] = {"rmse_with_base": r["metrics"]["rmse_with_base"],
                                 "rmse_wb0": base[0]["rmse"] if base else None}
    out["E13_direct"] = {"direct": direct, "grad": [_row(r, G_KEYS) for r in gm], "checks": checks}
    dt = sorted([r for r in _by(records, "e13-direct") if run(r) == "matched"], key=lambda r: r["factors"]["n"])
    gt = sorted([r for r in _by(records, "e13-grad") if run(r) == "matched"],
                key=lambda r: (r["factors"]["n"], OPT_ORDER[r["factors"]["opt"]], r["factors"]["epochs"]))
    out["E13_matched"] = {
        "direct": [{k: r["metrics"][k] if k != "n" else int(r["factors"]["n"])
                    for k in ("n", "rmse", "sec_median", "sec_spread", "n_coef")} for r in dt],
        "grad": [{"n": int(r["factors"]["n"]), "opt": r["factors"]["opt"], "epochs": int(r["factors"]["epochs"]),
                  "rmse": r["metrics"]["rmse"], "sec": r["metrics"]["sec"]} for r in gt]}
    out.update(_speed_and_verdicts(out, thrs, spec))
    return out


def _speed_and_verdicts(res: Dict[str, Any], thrs: List[float], spec: Dict[str, Any]) -> Dict[str, Any]:
    d, mt = res["E13_direct"], res["E13_matched"]
    sp: Dict[str, Any] = {}
    for r in d["direct"]:
        gs = [g for g in d["grad"] if (g["label"], g["n"]) == (r["label"], r["n"])]
        sp[f"{r['label']}|n={r['n']}"] = {
            "rmse_direct": r["rmse"], "best_grad_rmse": min(g["rmse"] for g in gs),
            **{f"thr={t:g}": _speedup(r, gs, t) for t in thrs}}
    a_max = max((g["epochs"] for g in mt["grad"] if g["opt"] == "adam"), default=None)
    for r in mt["direct"]:
        gs = [g for g in mt["grad"] if g["n"] == r["n"]]
        a = [g for g in gs if g["opt"] == "adam" and g["epochs"] == a_max]
        sp[f"matched-true|n={r['n']}"] = {
            "rmse_direct": r["rmse"], "best_grad_rmse": min(g["rmse"] for g in gs),
            **{f"thr={t:g}": _speedup(r, gs, t) for t in thrs},
            "vs_largest_adam": a[0]["sec"] / r["sec_median"] if a else None}
    rng = {}
    for t in thrs:
        v = [x[f"thr={t:g}"] for k, x in sp.items() if not k.startswith("matched-true")]
        v = [x for x in v if x is not None]
        rng[f"thr={t:g}"] = {"min": min(v), "max": max(v), "rows": len(v)} if v else None
    true = [x for k, x in sp.items() if k.startswith("matched-true")]
    others = [x for k, x in sp.items() if not k.startswith("matched-true")]
    ch = d["checks"]
    t5 = f"thr={float(spec.get('table_threshold', 0.05)):g}"
    ha = bool(true) and all(x["vs_largest_adam"] is not None and x["vs_largest_adam"] >= 10.0
                            and x["rmse_direct"] <= x["best_grad_rmse"] for x in true)
    best_gap = max(abs(x["best_grad_rmse"] / x["rmse_direct"] - 1.0) for x in others) if others else None
    hb = bool(others) and all(x[t5] is not None and x[t5] > 1.0 for x in others)
    hc = ch.get("L1_scale_dev", 1.0) < 1e-10 and ch.get("L2_scale_dev", 0.0) >= 1e-10
    res_n = [v for k, v in ch.items() if k.startswith("resid_n")]
    hd = bool(res_n) and all(v["rmse_with_base"] <= v["rmse_wb0"] for v in res_n)
    verdicts = {
        "H_A_true_matched_no_training_run_reaches_direct": all(x[t5] is None for x in true),
        "H_A_speedup_vs_largest_adam_min": min((x["vs_largest_adam"] for x in true), default=None),
        "H_A_supported": ha,
        "H_B_best_grad_vs_direct_max_abs_rel": best_gap,
        "H_B_supported": hb,
        "H_C_L1_linear": ch.get("L1_scale_dev", 1.0) < 1e-10,
        "H_C_L2_linear": ch.get("L2_scale_dev", 0.0) < 1e-10,
        "H_C_supported": hc,
        "H_D_supported": hd,
    }
    summ = [f"speed-up of the direct solve ({k}): " + (f"{v['min']:.1f}-{v['max']:.1f} over {v['rows']} rows"
                                                         if v else "none") for k, v in rng.items()]
    summ.append("H-A %s, H-B %s, H-C %s, H-D %s" % tuple("supported" if verdicts[f"H_{h}_supported"] else
                                                       "NOT supported" for h in "ABCD"))
    return {"speedup": sp, "speedup_range": rng, "verdicts": verdicts, "summary": summ}
