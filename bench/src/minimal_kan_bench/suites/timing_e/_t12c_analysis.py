"""Analysis kind ``t12c-cost`` (former T-ML-12c ``analyse12c.py``): HC-train / HC-inf (Holm on two) at
eps_H in the main mode (1 thread, float64), the declared sensitivity statistics, the noise rule, the
descriptive other tolerance and the crossover K*.  Rows are the former raw rows of the ``t12c-time``
records in file order (``line``); the plan comes from the ``t12c-plan`` record.

analysis.yaml keys: ``kind: t12c-cost``; ``threads`` (1), ``prec`` (f64) of the main mode, and ``run`` when more than one series exists.
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import _t12c_stats as S
from ._t12c_plan import GLOBAL, attempt_block, plan_digest


def _series(records, requested_run):
    selected = [r for r in records if r.get("method_name") in ("t12c-plan", "t12c-time")]
    runs = {r["factors"]["run"] for r in selected}
    if requested_run is None and len(runs) != 1:
        raise ValueError(f"T-ML-12c: select a series with 'run' in analysis.yaml (runs: {sorted(runs)})")
    run = requested_run if requested_run is not None else next(iter(runs))
    selected = [r for r in selected if r["factors"]["run"] == run and r.get("status") == "ok"]
    environments = {r.get("timing_environment") for r in selected}
    if len(environments) > 1 or (None in environments and any(r.get("execution_hash") for r in selected)):
        raise ValueError(f"T-ML-12c run {run!r}: missing or mixed timing environments; rerun the series")
    plans = [r["metrics"] for r in selected if r["method_name"] == "t12c-plan"]
    if len(plans) != 1:
        raise ValueError(f"T-ML-12c run {run!r}: expected one successful timing plan, got {len(plans)}")
    plan = plans[0]
    digest, rows = plan_digest(plan), []
    for r in selected:
        if r["method_name"] != "t12c-time":
            continue
        if r["metrics"].get("plan_sha256") != digest:
            raise ValueError(f"T-ML-12c run {run!r}: missing or mismatched timing plan digest; rerun the series")
        for a in r["metrics"]["attempts"]:
            if any(a[k] != r["factors"][k] for k in ("block", "threads", "prec")):
                raise ValueError(f"T-ML-12c run {run!r}: timing attempt does not match its cell factors")
            attempt_block(plan["blocks"], a, run)
            rows.append(a)
    if all("line" in a for a in rows):
        rows.sort(key=lambda a: a["line"])
    return plan, rows


def load_times_p3(rows, threads=1, prec="f64", stat="min"):
    cell, curve = {}, {}
    for r in rows:
        if (r.get("protocol") not in ("p3", "p4") or r.get("threads") != threads or r.get("prec") != prec
                or not r.get("valid") or not r.get("final")):
            continue
        key = (r["method"], r.get("family"), r["K"], r["d_in"])
        val = (r[f"fwd_{stat}"], r[f"fb_{stat}"])
        if r["kind"] == "cell":
            cell.setdefault((r["target"], r["eps"]), {})[key] = val
        else:
            curve[key] = val
    return cell, curve


def hc_verdicts(times, cells, fam_of, eps_H, block_times):
    hyp = {name: {"rows": S.analyse(times, cells, fam_of, eps_H, w, block_times)}
           for name, w in (("HC-train", 1), ("HC-inf", 0))}
    vs = {k: S.verdict(v["rows"], 0.05) for k, v in hyp.items()}
    order = sorted(vs, key=lambda k: vs[k]["p"] if vs[k]["p"] is not None else 1.0)
    advance = True
    for i, k in enumerate(order):
        # Holm is step-down: the more lenient threshold is available only
        # after all preceding hypotheses have been rejected.
        alpha = 0.05 / (2 - i) if advance else 0.025
        v = S.verdict(hyp[k]["rows"], alpha)
        hyp[k]["verdict"] = v
        advance = advance and v["outcome"] in ("win", "loss")
    return hyp


def noise_share(rows, plan_blocks, eps=None, threads=1, prec="f64"):
    planned = [(b["target"], b["eps"]) for b in plan_blocks
               if b["kind"] == "cell" and (b["target"] or "").startswith("c_") and (eps is None or b["eps"] == eps)]
    status = {}
    for r in rows:
        if (r.get("protocol") not in ("p3", "p4") or r.get("threads") != threads or r.get("prec") != prec
                or r.get("kind") != "cell" or not r.get("final")):
            continue
        status[(r["target"], r["eps"])] = bool(r.get("noisy"))
    noisy = [k for k in planned if status.get(k) is True]
    missing = [k for k in planned if k not in status]
    share = len(noisy) / len(planned) if planned else 0.0
    return {"eps": eps, "classC_cell_blocks": len(planned), "noisy": len(noisy), "missing": len(missing),
            "share": share, "threshold": S.NOISE_SHARE_MAX, "triggered": share > S.NOISE_SHARE_MAX,
            "noisy_blocks": [list(k) for k in noisy], "missing_blocks": [list(k) for k in missing]}


def apply_noise_rule(hyp, ns):
    if ns["triggered"]:
        for k in hyp:
            v = hyp[k]["verdict"]
            v["descriptive_outcome"] = v["outcome"]
            v["outcome"] = "not tested due to load"
    return hyp


def crossover(times, base, d=1):
    for K in sorted({k for (m, f, k, dd) in times if m == "phi_hat" and f == "T" and dd == d}):
        a = S.cost(times, "phi_hat", K, d, "T", 1)
        b = S.cost(times, base, K, d, None, 1)
        if a is not None and b is not None and a < b:
            return K
    return None


def crossover_report(times, plan_blocks, d=1):
    planned = sorted({b["K"] for b in plan_blocks if b["kind"] == "curve" and b["d_in"] == d})
    timed = {k for (m, f, k, dd) in times if m == "phi_hat" and f == "T" and dd == d}
    dropped = [K for K in planned if K not in timed or S.cost(times, "phi_hat", K, d, "T", 1) is None]
    out = {}
    for b in GLOBAL:
        if b == "fourier_per":
            continue
        ks = crossover(times, b, d)
        below = [K for K in planned if ks is not None and K < ks
                 and (K in dropped or S.cost(times, b, K, d, None, 1) is None)]
        out[b] = {"K_star": ks, "dropped_K_below": below, "K_star_is_upper_bound": bool(below)}
    return {"d_in": d, "dropped_K": dropped, "bases": out}


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    th, pr = int(spec.get("threads", 1)), str(spec.get("prec", "f64"))
    plan, rows = _series(records, spec.get("run"))
    plan_blocks = plan["blocks"]
    cells = {(c["target"], c["method"], c["eps"]): c for c in plan["cells"]}
    fam_of = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): v for k, v in plan["fam_of"].items()}
    targets_c = {t for (t, m, e) in cells if t.startswith("c_")}
    no_glob = sum(1 for t in targets_c if not any(cells.get((t, b, 1e-5), {}).get("node") for b in GLOBAL))
    eps_H = 1e-3 if no_glob >= 6 else 1e-5
    ns = noise_share(rows, plan_blocks, eps=eps_H, threads=th, prec=pr)
    res: Dict[str, Any] = {"protocol": "p4", "statistic": "min", "eps_H": eps_H, "n_classC": len(targets_c),
                           "no_global_at_1e-5": no_glob, "noise": ns, "hypotheses": {}, "sensitivity": {}}
    for stat in S.STATS:
        block_times, times = load_times_p3(rows, th, pr, stat)
        hyp = apply_noise_rule(hc_verdicts(times, cells, fam_of, eps_H, block_times), ns)
        if stat == "min":
            res["hypotheses"] = hyp
            other = 1e-5 if eps_H == 1e-3 else 1e-3
            res["descriptive_other_eps"] = {k: S.verdict(S.analyse(times, cells, fam_of, other, w, block_times),
                                                         0.05) for k, w in (("train", 1), ("inf", 0))}
            res["crossover"] = crossover_report(times, plan_blocks)
            ks = {b: v["K_star"] for b, v in res["crossover"]["bases"].items()}
            res["P_over_Kstar"] = {r["target"]: {b: (r["phi_K"] / ks[b] if ks.get(b) else None) for b in ks}
                                   for r in hyp["HC-train"]["rows"] if r.get("phi_K")}
        else:
            res["sensitivity"][stat] = {k: {x: hyp[k]["verdict"].get(x) for x in
                                            ("outcome", "n", "plus", "median_r", "ci95", "p")} for k in hyp}
    res["sensitivity_differs"] = {k: sorted(s for s in res["sensitivity"]
                                            if res["sensitivity"][s][k]["outcome"]
                                            != res["hypotheses"][k]["verdict"]["outcome"])
                                  for k in res["hypotheses"]}
    res["thresholds"] = {str(n): {"single": S.threshold(n, 0.05), "holm1": S.threshold(n, 0.025)}
                         for n in range(7, 13)}
    res["kind"] = "t12c-cost"
    res["summary"] = [f"{k}: {v['verdict']['outcome']} ({v['verdict']['plus']}/{v['verdict']['minus']}, "
                      f"median r {v['verdict']['median_r']:.3g}) at eps_H {eps_H:g}"
                      for k, v in res["hypotheses"].items() if v["verdict"].get("median_r") is not None]
    return res
