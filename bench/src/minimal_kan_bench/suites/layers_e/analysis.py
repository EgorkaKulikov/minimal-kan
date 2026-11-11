"""Analysis kind ``hetero-edges``: records -> the former raw structures and the verdicts of the plan
(former ``main()`` of ``run_e12_hetero.py`` / ``run_e12_revision.py`` / ``run_e12_scan_all_n.py``).

Result keys: H_A, stability, verdicts, H_C, H_B_pilot (as in E12-hetero.json without meta),
B1_n_extension, B1_cause, M2_dense_scan, M3_stability (as in E12-revision.json without meta), scan_all_n
(E12-scan-all-n.json), summary.  analysis.yaml keys: ns (columns of H-A, default 10/20/40), m2_ns (n of the
dense scan block, default 10/20), cross_implementation_note (copied into M3_stability).
"""
from __future__ import annotations

from typing import Any, Dict, List

from ._edges import CONFIG_TAGS
from ._targets import make_targets

UNI = ("uni-T", "uni-H", "uni-B")
HET = ("hetero", "hetero-wrong", "hetero-TH")


def _by(records: List[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    return [r for r in records if r.get("status") == "ok" and r.get("method_name") == name]


def _key(n) -> str:
    return str(int(n))


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    TG = make_targets()
    ns = [_key(n) for n in spec.get("ns", (10, 20, 40))]
    out: Dict[str, Any] = {"kind": "hetero-edges"}
    # ---- H-A ----------------------------------------------------------------------------------------
    ha: Dict[str, Any] = {}
    for r in _by(records, "he-edges"):
        t, f = r["target"][3:], r["factors"]
        blk = ha.setdefault(t, {"note": TG[t].note, "d": TG[t].d, "oracle": list(TG[t].oracle), "rows": {}})
        specs = [list(s) for s in r["node"]["specs"]]
        row = blk["rows"].setdefault(f["config"], {"specs": specs, "by_n": {}})
        row["by_n"][_key(f["n"])] = dict(r["metrics"])
    for t, blk in ha.items():
        order = [c for c in CONFIG_TAGS if c in blk["rows"]]
        rows = {}
        for c in order:
            row = blk["rows"][c]
            row["by_n"] = {n: row["by_n"][n] for n in sorted(row["by_n"], key=int)}
            same = len({tuple(s) for s in row["specs"]}) == 1
            rows[c] = {"specs": row["specs"], "by_n": row["by_n"], "all_edges_same": same,
                       "intended_hetero_collapsed": c in HET and same}
        blk["rows"] = rows
    order_t = [t for t in ("mix2", "mix3", "same2", "none2") if t in ha]
    out["H_A"] = {t: ha[t] for t in order_t}
    # ---- stability ----------------------------------------------------------------------------------
    stab: Dict[str, Any] = {}
    for r in _by(records, "he-stability"):
        f = r["factors"]
        stab.setdefault(r["target"][3:], {}).setdefault(f["config"], {})[f["variant"]] = r["metrics"]["rel_l2"]
    out["stability"] = stab
    # ---- verdicts -----------------------------------------------------------------------------------
    verdicts: Dict[str, Any] = {}
    for t in ("mix2", "mix3"):
        if t not in ha:
            continue
        rows = ha[t]["rows"]
        het = rows["hetero"]["by_n"]
        best_uni = {n: min(rows[u]["by_n"][n]["rel_l2"] for u in UNI) for n in ns}
        ratio = {n: best_uni[n] / max(het[n]["rel_l2"], 1e-300) for n in ns}
        uni_b = {n: rows["uni-B"]["by_n"][n]["rel_l2"] for n in ns}
        c1 = all(het[n]["rel_l2"] < 1e-12 for n in ns)
        c2 = best_uni[ns[0]] > 1e-4
        c3 = uni_b[ns[0]] <= 10.0 * best_uni[ns[0]]
        verdicts[t] = {"hetero": {n: het[n]["rel_l2"] for n in ns}, "best_uniform": best_uni, "uni_B": uni_b,
                       "ratio": ratio, "c1_hetero_below_1e-12": c1, "c2_best_uniform_above_1e-4": c2,
                       "c3_uniB_within_10x_of_best_uniform": c3, "H_A_supported": bool(c1 and c2 and c3)}
    for t in ("same2", "none2"):
        if t not in ha:
            continue
        rows = ha[t]["rows"]
        vals = {c: rows[c]["by_n"][ns[0]]["rel_l2"] for c in CONFIG_TAGS}
        collapsed = [c for c in CONFIG_TAGS if rows[c]["intended_hetero_collapsed"]]
        best_uni = min(vals[u] for u in UNI)
        ratio = (vals["hetero-TH"] / best_uni) if best_uni > 1e-13 else None
        verdicts[t] = {"values_n10": vals, "intended_hetero_collapsed": collapsed,
                       "heteroTH_over_best_uniform": ratio, "ratio_suppressed_machine_floor": ratio is None,
                       "control_passed": vals["hetero-TH"] >= best_uni}
    out["verdicts"] = verdicts
    # ---- H-C ----------------------------------------------------------------------------------------
    out["H_C"] = {r["target"][3:]: dict(r["metrics"]) for r in _by(records, "he-select")}
    # ---- H-B pilot ----------------------------------------------------------------------------------
    pil: Dict[int, Dict[str, Any]] = {}
    for r in _by(records, "he-pilot"):
        pil.setdefault(int(r["factors"]["L"]), {})[r["factors"]["scheme"]] = dict(r["metrics"])
    hb: Dict[str, Any] = {}
    for L in sorted(pil):
        row = {s: pil[L][s] for s in ("uni-T", "uni-B", "hetero") if s in pil[L]}
        if "hetero" not in row:                  # L = 1: the scheme coincides with uni-T
            row = {"uni-T": row["uni-T"], "uni-B": row["uni-B"], "hetero": row["uni-T"]}
        mt, mb, mh = row["uni-T"]["median"], row["uni-B"]["median"], row["hetero"]["median"]
        row["gain_uniT_over_uniB"] = mb / mt if mt > 0 else float("inf")
        row["gain_hetero_over_uniB"] = mb / mh if mh > 0 else float("inf")
        hb[f"L{L}"] = row
    out["H_B_pilot"] = hb
    _revision(records, spec, out)
    out["summary"] = _summary(out)
    return out


def _revision(records: List[Dict[str, Any]], spec: Dict[str, Any], out: Dict[str, Any]) -> None:
    ext = {_key(r["factors"]["n"]): dict(r["metrics"]) for r in _by(records, "he-extension")}
    out["B1_n_extension"] = {n: ext[n] for n in sorted(ext, key=int)}
    rep = {_key(r["factors"]["n"]): r["metrics"] for r in _by(records, "he-repro")}
    cause = {}
    for n in sorted(rep, key=int):
        het = ext[n]["hetero"] if n in ext else None
        rt, rh = rep[n]["repro_T"], rep[n]["repro_H"]
        cause[n] = {"hetero": het, "repro_T": rt, "repro_H": rh,
                    "hetero_over_repro": (het / max(rt, rh)) if het is not None else None}
    out["B1_cause"] = cause
    scan = {_key(r["factors"]["n"]): r["metrics"] for r in _by(records, "he-scan")}
    m2 = {}
    for n in [_key(x) for x in spec.get("m2_ns", (10, 20))]:
        if n not in scan or "second" not in scan[n]:
            continue
        s = scan[n]
        m2[n] = {"variants_scanned": s["variants_scanned"], "best_name": s["best_name"],
                 "best_value": s["best_value"], "second": list(s["second"]), "hetero": s["hetero"],
                 "gap_orders": s["gap_orders"], "uniform_below_1e-12": list(s["below_1e12"])}
    out["M2_dense_scan"] = m2
    m3: Dict[str, Any] = {r["factors"]["config"]: dict(r["metrics"]) for r in _by(records, "he-spread")}
    if spec.get("cross_implementation_note"):
        m3["cross_implementation_note"] = dict(spec["cross_implementation_note"])
    out["M3_stability"] = m3
    out["scan_all_n"] = {n: {k: v for k, v in scan[n].items() if k != "second"} for n in sorted(scan, key=int)}


def _summary(res: Dict[str, Any]) -> List[str]:
    lines = []
    for t, v in res["verdicts"].items():
        if "H_A_supported" in v:
            n0 = next(iter(v["hetero"]))
            lines.append(f"{t}: hetero={v['hetero'][n0]:.3e} (n={n0}), best uniform={v['best_uniform'][n0]:.3e}"
                         f" -> criteria {v['c1_hetero_below_1e-12']}/{v['c2_best_uniform_above_1e-4']}/"
                         f"{v['c3_uniB_within_10x_of_best_uniform']}, H-A supported: {v['H_A_supported']}")
        else:
            lines.append(f"{t}: control passed: {v['control_passed']}, collapsed: {v['intended_hetero_collapsed']}")
    for t, v in res["H_C"].items():
        lines.append(f"H-C {t}: chosen {v['chosen']}, oracle {v['oracle']}, match {v['match']}")
    for n, v in res["scan_all_n"].items():
        lines.append(f"scan n={n}: hetero={v['hetero']:.2e} best uniform {v['best_name']}={v['best_value']:.2e}"
                     f" gap {v['gap_orders']:.1f} orders, uniform below 1e-12: {v['below_1e12'] or 'none'}")
    return lines
