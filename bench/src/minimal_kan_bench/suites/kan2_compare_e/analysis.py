"""Analysis kind ``kan2-ec2``: the former summarize_ec2.py (raw/EC2-summary.txt byte for byte) and the verdicts
H-EC2a (timing: read from the STORED EC2t files, never recomputed) and H-EC2b (nodal vs coef, tab:C-nodal).

analysis.yaml: ``timing_raw`` -- glob of the stored EC2t-<cfg>.json (absolute, or relative to the repository
root). Part summaries are recomputed from the records (former ec2_nets.summary)."""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List

from ...common.paths import resolve_repo_path
from ._nets import summary as part_summary
from ._summary import summarise

META = ("part", "cfg", "variant", "arch", "tau", "tau_src", "theta", "partial", "head_short")


def former(rec: Dict[str, Any]) -> Dict[str, Any]:
    m = {k: v for k, v in rec["metrics"].items() if k not in META}
    m["status"] = rec["node"].get("status")
    m["error"] = rec["node"].get("error")
    return m


def parts(records: List[Dict[str, Any]]) -> Dict[tuple, Dict[str, Any]]:
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in sorted(records, key=lambda r: r["seed"]):
        by.setdefault(r["metrics"]["part"], []).append(r)
    D = {}
    for p in sorted(by, key=lambda p: f"EC2-{p}.json"):
        rs = by[p]
        m = rs[0]["metrics"]
        recs = [former(r) for r in rs]
        D[(m["cfg"], m["variant"])] = dict(arch=m["arch"], tau=m["tau"], tau_src=m["tau_src"], theta=m["theta"],
                                           partial=any(r["metrics"]["partial"] for r in rs),
                                           head_short=m["head_short"], records=recs,
                                           summary=part_summary(recs))
    return D


def timing(spec: Dict[str, Any]) -> Dict[str, Any]:
    pat = spec["timing_raw"]
    pat = resolve_repo_path(pat, spec)
    T = {}
    for f in sorted(glob.glob(pat)):
        if f.endswith(".stamp.json"):
            continue
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        T[os.path.basename(f)[len("EC2t-"):-len(".json")]] = d
    if not T:
        raise FileNotFoundError(f"kan2-ec2: no stored EC2t timing file matches {pat!r} (timing_raw)")
    return T


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    D, T = parts(records), timing(spec)
    text, v = summarise(D, T)
    res: Dict[str, Any] = {"kind": "kan2-ec2", "n_records": len(records), "n_parts": len(D), **v}
    res["part_summaries"] = {f"{c}_{w}": d["summary"] for (c, w), d in D.items()}
    res["tables"] = {"EC2-summary.txt": text}
    b = v["H-EC2b"]
    res["summary"] = ["H-EC2a %s (stored timing); H-EC2b: %s" % (
        v["H-EC2a"]["verdict"], "; ".join(f"{k} {x['outcome']} {x['ratio']:.3f} {x['nodal_worse']}/10 "
                                         f"p={x['p']:.3g}" for k, x in b.items()))]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return dict(res["tables"])
