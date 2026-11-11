"""Analysis kind ``basis-stability`` (former E15): rebuilds the payloads of the former raw files from the rows.

Output: ``stability`` in the shape of the former E15-stability.json (shape_scale_ref, ns, families, scale_scan,
scale_invariance with the derived n = -1 rows den_min_spread = (max - min) / max(|max|, 1e-300) of den_min over
n, shift {rows, substitution}, ranges {T, H, B}, mp_control) and ``scale`` in the shape of E15-scale.json (scale,
thresholds, repro_far, pi_window {fine, exact, window_all_ok}, dimensions, scales, ns), plus ``summary``: working
range per family, the limiting indicator, and the verdicts window_all_ok and shift_legal (p != q).
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import _bs_blocks as BB

__all__ = ["analyse"]


def _rows(records: List[Dict[str, Any]], block: str) -> List[Dict[str, Any]]:
    got = sorted((int(r["node"]["row"]), r["metrics"]) for r in records
                 if r.get("status") == "ok" and (r.get("node") or {}).get("block") == block)
    return [m for _, m in got]


def _invariance(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out, i = [], 0
    for fam in ("T", "H"):
        for s in (0.4, 2.0):
            grp = [r for r in rows[i:i + len(BB.NS)]]
            i += len(BB.NS)
            out += grp
            dm = [r["den_min"] for r in grp]
            if grp:
                out.append(dict(family=fam, n=-1, scale=s,
                                den_min_spread=(max(dm) - min(dm)) / max(abs(max(dm)), 1e-300)))
    return out


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    R = {b: _rows(records, b) for b in BB.BLOCKS}
    rng = {r["family"]: r for r in R["ranges"]}
    stability = dict(shape_scale_ref=BB.REF, ns=list(BB.NS), families={"rows": R["families"]},
                     scale_scan={"rows": R["scale_scan"]}, scale_invariance={"rows": _invariance(R["scale_invariance"])},
                     shift={"rows": R["shift"], "substitution": R["substitution"]}, ranges=rng,
                     mp_control={"rows": R["mp_control"]})
    fine = R["pi_fine"]
    mono = all(r["ok_10"] > 0.5 and r["ok_20"] > 0.5 and r["ok_40"] > 0.5 for r in fine)
    scale = dict(scale={"rows": R["scale"]}, thresholds={"rows": R["thresholds"]},
                 repro_far={"rows": R["repro_far"]},
                 pi_window={"fine": fine, "exact": R["pi_exact"], "window_all_ok": bool(mono)},
                 dimensions={"rows": R["dimensions"]}, scales=list(BB.SCALES), ns=[10, 40, 80])
    summary = {
        "ranges": {f: {k: rng[f].get(k) for k in ("lower", "upper", "first_fail", "limiting", "nonneg")}
                   for f in ("T", "H") if f in rng},
        "thresholds": {f"{r['family']}@{r['c1_tol']:g}": {"upper": r["upper"], "limiting": r["limiting"]}
                       for r in R["thresholds"]},
        "pi_window_all_ok": bool(mono),
        "shift_legal_p_ne_q": [bool(r["shift_legal"]) for r in R["substitution"] if r["p"] != r["q"]],
    }
    return {"kind": "basis-stability", "stability": stability, "scale": scale, "summary": summary}
