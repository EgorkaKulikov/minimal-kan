"""Analysis kind ``e14-timing`` (former E14): the per-run summaries of the former raw files rebuilt from the
records (M1 summaries recomputed from the replicate times), the sign-test verdicts against the built-in
control, the ranges quoted in the text, and a check that the recomputed M1 summaries equal the stored ones.

analysis.yaml keys: ``kind: e14-timing``; ``table_run`` (run that the tables are made from); ``alpha``
(sign test, default 0.05).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from ...compare import compare_json
from ._e14_blocks import BUILD_FAMILIES, FAMILIES
from ._e14_stats import m1_summary, summarize

RIVALS = ("T", "H", "cheb")


def _by_run(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, list]]:
    out: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("status") != "ok":
            continue
        out[r["factors"]["run"]][r["method_name"]].append(r)
    return out


def _m1(recs) -> List[Dict[str, Any]]:
    rows = []
    for r in sorted(recs, key=lambda r: int(r["factors"]["n"])):
        m = r["metrics"]
        s = m1_summary(m["per_epoch"], FAMILIES)
        warm = m.get("warmup_summary") or {f: summarize([w[f] for w in m["warmup"]]) for f in FAMILIES}
        rows.append(dict(n=int(r["factors"]["n"]), t=s["t"], warm=warm, eta=s["eta"], vs_ctrl=s["vs_ctrl"],
                         n_coef=m["n_coef"], sign=s["sign"]))
    return rows


def _m2(recs) -> List[Dict[str, Any]]:
    order = {f: i for i, f in enumerate(FAMILIES)}
    rows = []
    for r in sorted(recs, key=lambda r: (r["target"] != "e14:harm1d", order[r["factors"]["family"]])):
        rows.append(dict(target=r["target"][4:], family=r["factors"]["family"], n=int(r["factors"]["n"]),
                         **r["metrics"]))
    return rows


def _m3(recs) -> List[Dict[str, Any]]:
    rows = []
    for r in sorted(recs, key=lambda r: int(r["factors"]["n"])):
        m = r["metrics"]
        s = m.get("build_summary") or {f: summarize(m["build"][f]) for f in BUILD_FAMILIES}
        rows.append(dict(n=int(r["factors"]["n"]), **s))
    return rows


def _cheb_speedup(m2) -> list[float] | None:
    hits = {(r["target"], r["family"], e): h["seconds"] for r in m2 for e, h in r["hit"].items() if h}
    speed = []
    for (t, f, e), s in sorted(hits.items()):
        if f == "cheb":
            speed += [hits[(t, g, e)] / s for g in ("B", "T", "H") if (t, g, e) in hits]
    return [min(speed), max(speed)] if speed else None


def _speedup_summary(speed: list[float] | None) -> str:
    if speed is None:
        return "no comparable pairs reached the same tolerance"
    return f"cheb faster x{speed[0]:.2f}-{speed[1]:.2f}"


def _ranges(run: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    m1, m2 = run["m1"], run["m2"]
    eta = {f: [c["eta"][f]["median"] for c in m1] for f in ("T", "H", "B_ctrl")}
    pos = [c["sign"][f]["pos"] for c in m1 for f in ("T", "H")]
    pv = [c["sign"][f]["p"] for c in m1 for f in ("T", "H")]
    verdict = {str(c["n"]): {f: ("slower" if c["sign"][f]["p"] < alpha and c["sign"][f]["pos"] > c["sign"][f]["n"] / 2
                                 else "faster" if c["sign"][f]["p"] < alpha else "indistinguishable")
                             for f in RIVALS} for c in m1}
    return {"eta_median_T": [min(eta["T"]), max(eta["T"])], "eta_median_H": [min(eta["H"]), max(eta["H"])],
            "eta_median_TH": [min(eta["T"] + eta["H"]), max(eta["T"] + eta["H"])],
            "eta_ctrl_abs_max": max(abs(v) for v in eta["B_ctrl"]),
            "sign_pos_TH": [min(pos), max(pos)], "sign_n": m1[0]["sign"]["T"]["n"] if m1 else 0,
            "sign_p_max_TH": max(pv) if pv else None, "verdict": verdict,
            "cheb_speedup": _cheb_speedup(m2),
            "unreachable": sorted(f"{r['target']}|{r['family']}|{e}" for r in m2
                                  for e, u in (r.get("unreachable_at_n") or {}).items() if u),
            "best_over_ceiling_unreached_max": max((r["best_over_ceiling"] for r in m2
                                                    if any((r.get("unreachable_at_n") or {}).values())), default=None)}


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    alpha = float(spec.get("alpha", 0.05))
    runs: Dict[str, Any] = {}
    for run, blocks in sorted(_by_run(records).items()):
        runs[run] = {"m1": _m1(blocks.get("e14-m1", [])), "m2": _m2(blocks.get("e14-m2", [])),
                     "m3": _m3(blocks.get("e14-m3", []))}
    out: Dict[str, Any] = {"kind": "e14-timing", "alpha": alpha, "table_run": spec.get("table_run"),
                           "runs": runs, "ranges": {r: _ranges(v, alpha) for r, v in runs.items() if v["m1"]}}
    out["summary"] = [f"{r}: eta_T,H median {x['eta_median_TH'][0]:+.4f}..{x['eta_median_TH'][1]:+.4f}, "
                      f"sign {x['sign_pos_TH'][0]}-{x['sign_pos_TH'][1]}/{x['sign_n']}, p <= {x['sign_p_max_TH']:.3g}, "
                      f"{_speedup_summary(x['cheb_speedup'])}"
                      for r, x in out["ranges"].items()]
    out["summary"].extend(f"{r}: {_speedup_summary(_cheb_speedup(v['m2']))}"
                          for r, v in runs.items() if not v["m1"] and v["m2"])
    return out


def stored_summary_diffs(res: Dict[str, Any], raw: Dict[str, Any], run: str) -> List[Dict[str, Any]]:
    """Recomputed M1 summaries vs the summaries stored in a former raw file (keys t, warm, eta, vs_ctrl,
    sign where stored); exact comparison (rtol 0)."""
    out = []
    for new, old in zip(res["runs"][run]["m1"], raw["m1"]):
        for k in ("t", "warm", "eta", "vs_ctrl", "sign", "n_coef"):
            if k in old:
                out += compare_json(old[k], new[k], rtol=0.0, path=f"m1[n={old['n']}].{k}")
    return out
