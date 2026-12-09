"""Analysis kind ``equal-budget-pilot``: the former analyse_pilot.py and check_n5_rbf.py --analyse.

``pilot_summary`` = former raw/pilot_summary.json: status counts, divergences, ranking criterion of T-ML-10-p3
(per method and cell, the configuration chosen by the median over selection seeds of RMSE_val at 2000 epochs
must be at most 10 % worse at 10000 epochs than the best configuration at 10000), the sequential timings and
the median pool s/epoch per method.  ``n5_summary`` = former raw/n5_rbf_summary.json: per LayerNorm arm the
configuration with the minimal median RMSE_val at best-up-to 10000 / 2000 and the order of configurations.
Records are processed in their stored order (ties of ``min`` resolve as in the former scripts).  Selection
uses validation RMSE only.
"""
from __future__ import annotations

import math
import statistics as st
from collections import defaultdict
from typing import Any, Dict, List

TP = "t10:"


def _former_row(r: Dict[str, Any]) -> Dict[str, Any]:
    f = r["factors"]
    row = dict(r["metrics"])
    row.update(method=r["method"].removeprefix("t10-"), target=r["target"].removeprefix(TP), P=f["P"],
               cfg_id=f["cfg"], seed=r["seed"], status=row.pop("job_status"))
    if "ln" in f:
        row["rbf_layernorm"] = bool(f["ln"])
    return row


def _med(rs, ep):
    v = [r.get(f"rmse_val_{ep}", float("nan")) for r in rs]
    v = [x if (x is not None and math.isfinite(x) and x >= 0) else float("inf") for x in v]
    return st.median(v) if v else float("inf")


def pilot_summary(recs: List[Dict[str, Any]], tim: List[Dict[str, Any]], tol: float = 1.10,
                  *, expected_jobs=None) -> Dict[str, Any]:
    """Compare complete seed groups within each (target, budget, method) cell.

    Directory analysis supplies the configured job plan; standalone callers
    without a plan infer the required seed set from each observed (target, P).
    """
    by = defaultdict(list)
    seeds = defaultdict(set)
    observed = set()
    status = defaultdict(int)
    for r in recs:
        key = (r["target"], r["P"], r["method"], r["cfg_id"], r["seed"])
        if key in observed:
            raise ValueError(f"duplicate pilot job {key}")
        observed.add(key)
        by[key[:4]].append(r)
        seeds[key[:2]].add(key[-1])
        status[r["status"]] += 1
    plan = (set(expected_jobs) if expected_jobs is not None else
            {(*key, seed) for key in by for seed in seeds[key[:2]]})
    if observed - plan:
        raise ValueError("pilot records contain jobs outside the configured plan")
    missing = plan - observed
    required = defaultdict(set)
    for *key, seed in plan:
        required[tuple(key)].add(seed)
    cells = sorted({key[:3] for key in required})
    budgets = defaultdict(set)
    for target, P, _ in cells:
        budgets[target].add(P)
    ok = [r for r in recs if r["status"] == "ok"]
    div = [r for r in ok if r["diverged"]]
    nonfin = [r for r in ok if r.get("nonfinite_at")]
    rank = []
    unranked = []
    for target, P, m in cells:
        # Keep stored candidate order for the historical tie convention.
        cfgs = {key[3]: rs for key, rs in by.items() if key[:3] == (target, P, m)
                and {x["seed"] for x in rs} == required[key]
                and all(x["status"] == "ok" for x in rs)}
        m2 = {c: _med(rs, 2000) for c, rs in cfgs.items()}
        m10 = {c: _med(rs, 10000) for c, rs in cfgs.items()}
        if not m2 or not any(map(math.isfinite, m2.values())) or not any(map(math.isfinite, m10.values())):
            unranked.append([target, P, m])
            continue
        c2, c10 = min(m2, key=m2.get), min(m10, key=m10.get)
        ratio = (m10[c2] / m10[c10] if m10[c10] > 0 else
                 (1.0 if m10[c2] == 0 else float("inf")))
        r = {"target": target, "method": m, "K_eff": len(cfgs), "cfg_2000": c2, "cfg_10000": c10,
             "val10_of_c2000": m10[c2], "val10_best": m10[c10], "ratio": ratio, "pass": ratio <= tol}
        # Preserve the historical single-budget schema, but identify budgets
        # explicitly when multiple budgets for the same target are compared.
        if len(budgets[target]) > 1:
            r["P"] = P
        rank.append(r)
    ep_t = defaultdict(list)
    for r in ok:
        ep_t[r["method"]].append(r["s_per_epoch"])
    out = {"n_jobs": len(recs), "status": dict(status), "n_diverged": len(div), "n_nonfinite": len(nonfin),
           "share_diverged": len(div) / max(len(ok), 1), "ranking": rank,
           "all_pass": bool(rank) and not missing and not unranked and all(x["pass"] for x in rank),
           "timings_seq": tim, "pool_s_per_epoch_median": {m: st.median(v) for m, v in ep_t.items()}}
    if missing:
        out["missing_jobs"] = len(missing)
    if unranked:
        out["unranked_cells"] = unranked
    return out


def n5_summary(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    res = {}
    for ln in (True, False):
        rs = [r for r in recs if r["rbf_layernorm"] == ln and r["status"] == "ok"]
        by: Dict[int, list] = {}
        for r in rs:
            by.setdefault(r["cfg_id"], []).append(r)
        med = {ep: {c: st.median(x[f"rmse_val_{ep}"] for x in v) for c, v in by.items()} for ep in (2000, 10000)}
        order = sorted(med[10000], key=med[10000].get)
        res[str(ln)] = {"n_ok": len(rs), "n_div": sum(r["diverged"] for r in rs),
                        "P_act": sorted({r["P_act"] for r in rs}), "best_10000": order[0],
                        "best_2000": min(med[2000], key=med[2000].get), "val_best": med[10000][order[0]],
                        "order": order, "med_test_like": {str(c): v for c, v in med[10000].items()}}
    return res


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    parts: Dict[str, list] = defaultdict(list)
    for r in records:
        if r.get("status") == "ok":
            parts[r["factors"]["part"]].append(_former_row(r))
    tim = [{"method": r["method"], "target": r["target"], "P": r["P"], "size": r.get("size"),
            "P_act": r.get("P_act"), "s_per_epoch": r.get("s_per_epoch"), "status": r["status"]}
           for r in parts["timing"]]
    out: Dict[str, Any] = {"kind": "equal-budget-pilot"}
    if parts["pilot"]:
        plan = None
        if spec.get("_exp_dir"):
            from ...config import load_config
            from ...tasks.base import get_task
            task = get_task(load_config(spec["_exp_dir"]))
            plan = {(j["target"], j["P"], j["method"], j["cfg_id"], seed)
                    for cell, seed, j in task.nodes() if dict(cell.factors)["part"] == "pilot"}
        out["pilot_summary"] = pilot_summary(parts["pilot"], tim, float(spec.get("ranking_tol", 1.10)),
                                             expected_jobs=plan)
    if parts["n5"]:
        out["n5_summary"] = n5_summary(parts["n5"])
    return out


def _e(x) -> str:
    return f"{x:.3e}"


def tables(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    out = {}
    s = res.get("pilot_summary")
    if s:
        lines = [f"jobs {s['n_jobs']}; status {s['status']}; diverged {s['n_diverged']} "
                 f"({100 * s['share_diverged']:.2f} %); non-finite {s['n_nonfinite']}", "",
                 "| cell | method | K | cfg@2000 | cfg@10000 | val10(c2000) | val10(best) | ratio | pass |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for x in s["ranking"]:
            cell = f"{x['target']} (P={x['P']})" if "P" in x else x["target"]
            lines.append(f"| {cell} | {x['method']} | {x['K_eff']} | {x['cfg_2000']} | {x['cfg_10000']} | "
                         f"{_e(x['val10_of_c2000'])} | {_e(x['val10_best'])} | {x['ratio']:.3f} | {x['pass']} |")
        out["pilot-ranking.md"] = "\n".join(lines) + "\n"
    n = res.get("n5_summary")
    if n:
        lines = ["| LayerNorm | ok | diverged | P_act | best@10000 | best@2000 | median RMSE_val (best) |",
                 "|---|---|---|---|---|---|---|"]
        for k in ("True", "False"):
            v = n[k]
            lines.append(f"| {'on' if k == 'True' else 'off'} | {v['n_ok']} | {v['n_div']} | {v['P_act']} | "
                         f"{v['best_10000']} | {v['best_2000']} | {_e(v['val_best'])} |")
        out["n5-rbf.md"] = "\n".join(lines) + "\n"
    return out


def _register() -> None:
    from ...analysis import register_analysis
    register_analysis("equal-budget-pilot", analyse, tables)


_register()
