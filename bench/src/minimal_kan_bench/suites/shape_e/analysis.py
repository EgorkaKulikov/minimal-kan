"""Analysis kind ``shape-recovery``: the former ES2/ES4 texts from stored records --
ES24-summary-A22.txt (summarize_es24.py), ES24-boundary-A22.txt (es24_boundary_stats.py),
ES24-extra-A22.txt (es24_extra_stats.py), xcheck-vika.txt (xcheck_vika*.py, without the timing
suffix of each line) -- plus the verdicts and an integrity block (counts, errors, NaN/Inf) in analysis.json.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List

from . import _summary_es2 as S2
from . import _summary_es4 as S4
from ._xcheck import HEAD_A, HEAD_B


def _bad_floats(o):
    if isinstance(o, float):
        return int(math.isnan(o) or math.isinf(o))
    if isinstance(o, dict):
        return sum(_bad_floats(v) for v in o.values())
    if isinstance(o, list):
        return sum(_bad_floats(v) for v in o)
    return 0


def _split(records: List[Dict[str, Any]]):
    es2, es4, xa, xb, san, err = [], {"f1": [], "f2": [], "ET": []}, [], [], [], 0
    for r in records:
        f, m = r["factors"], r["metrics"]
        if r["node"].get("status") != "ok":
            err += 1
            continue
        if r["method"] == "shape:recover":
            _, fam, th = r["target"].split(":")
            es2.append(dict(m, fam=fam, th_true=[float(v) for v in th.split("/")], n=f["n"], K=f["K"],
                            sigma=f["sigma"], seed=r["seed"]))
        elif r["method"] == "shape:regimes":
            es4[r["target"].split(":")[1]].append(dict(m, eps=f["eps"], grid=f["grid"]))
        else:
            part = r["target"].split(":")[1]
            {"A": xa, "B": xb, "sanity": san}[part].append(m["line"])
    return es2, es4, xa, xb, san, err


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    es2, es4, xa, xb, san, err = _split(records)
    res: Dict[str, Any] = {"kind": "shape-recovery", "n_es2": len(es2),
                           "n_es4_configs": {k: len(v) for k, v in es4.items()}, "n_xcheck": len(xa) + len(xb),
                           "n_error": err}
    tabs: Dict[str, str] = {}
    if es2 and all(es4.values()):
        o = S2.Out()
        res["ES2"] = S2.es2(es2, o)
        res["ES4"] = S4.es4(es4, o)
        tabs["ES24-summary-A22.txt"] = "\n".join(o) + "\n"
        o = S2.Out()
        res["boundary"] = S2.boundary(es2, o)
        tabs["ES24-boundary-A22.txt"] = "\n".join(o) + "\n"
        o = S2.Out()
        res["extra"] = S2.extra_es2(es2, o)
        S4.extra_es4(es4, o)
        tabs["ES24-extra-A22.txt"] = "\n".join(o) + "\n"
        st = Counter(S2.tgt(r) for r in es2 if "stlsq" in r)
        res["integrity"] = {
            "es2_per_target": dict(sorted(Counter(S2.tgt(r) for r in es2).items())),
            "es2_stlsq_per_target": dict(sorted(st.items())),
            "es2_duplicates": sum(v > 1 for v in Counter(
                (S2.tgt(r), r["n"], r["K"], r["sigma"], r["seed"]) for r in es2).values()),
            "es2_nan_inf": _bad_floats(es2), "es4_nan_inf": _bad_floats(es4),
            "es4_modes": {p: [[len(c["mode1"]), len(c["mode2"]), len(c["mode3"])] for c in v]
                          for p, v in es4.items()},
            "dir_E_test_ge_0.5": sum(r["dir"]["E_test"] >= .5 for r in es2)}
    if xa and xb and san:
        ln = [HEAD_A, san[0]] + xa + ["", HEAD_B] + xb
        tabs["xcheck-vika.txt"] = "\n".join(ln) + "\n"
        res["xcheck_verdicts"] = dict(sorted(Counter(x.rsplit("-> ", 1)[1] for x in xa + xb).items()))
    res["tables"] = tabs
    h = res.get("ES2", {})
    res["summary"] = [f"shape-recovery: ES2 {len(es2)} runs, ES4 {sum(map(len, es4.values()))} configs, "
                      f"xcheck {len(xa) + len(xb)} scans, errors {err}"
                      + (f"; H-ES2 s2b {h['H-ES2_s2b']} dir {h['H-ES2_dir']}; H-ES4 {res['ES4']['H-ES4']}"
                         if h else "")]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return dict(res["tables"])
