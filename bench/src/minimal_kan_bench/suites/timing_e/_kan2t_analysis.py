"""Analysis kind ``kan2-step-time``: the timing parts of the former kan2 experiments EC2 (EC2-t, H-EC2a) and
EX2 (EX2-t, time-to-accuracy column of the damped harmonic, new-kan2 tab:C-damped) from the stored runs.

analysis.yaml keys: ``kind: kan2-step-time``; ``ec2_train_raw`` -- glob of the stored EC2 training files
EC2-<cfg>_<variant>.json; ``ex2_train_raw`` -- glob of the stored EX2 training files EX2-EX2_train_*.json
(absolute or relative to the repository root).  The training records are read only (non-time inputs: E,
checkpoints, s_adam, k_lbfgs, reached); nothing is retrained or re-timed.

Tables: ``EC2t-columns.txt`` -- per variant the time columns of the former raw/EC2-summary.txt
(``var* t_tol_med | Adam ms med[q1,q3] /B | LBFGS eval ms /B``) and the H-EC2a block verbatim;
``EX2t-columns.txt`` -- the t_tol column of the former raw/EX-summary.txt (pairwise tau line, per-cell outcome).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from ._kan2t_ec2 import analyse_ec2
from ._kan2t_ex2 import analyse_ex2

REPO = Path(__file__).resolve().parents[5]


def _files(pat: str) -> List[str]:
    pat = pat if os.path.isabs(pat) else str(REPO / pat)
    out = sorted(f for f in glob.glob(pat) if not f.endswith(".stamp.json"))
    if not out:
        raise FileNotFoundError(f"kan2-step-time: no stored file matches {pat!r}")
    return out


def _load(f: str) -> Dict[str, Any]:
    with open(f, encoding="utf-8") as fh:
        return json.load(fh)


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    ec2_train = {(d["cfg"], d["variant"]): d for d in map(_load, _files(spec["ec2_train_raw"]))}
    ex2_train = [r for f in _files(spec["ex2_train_raw"]) for r in _load(f)["records"]]
    ec2 = analyse_ec2(records, ec2_train)
    ex2 = analyse_ex2(records, ex2_train)
    res: Dict[str, Any] = {"kind": "kan2-step-time", "n_records": len(records),
                           "EC2t": {k: v for k, v in ec2.items() if k != "text"},
                           "EX2t": {k: v for k, v in ex2.items() if k != "text"},
                           "tables": {"EC2t-columns.txt": ec2["text"], "EX2t-columns.txt": ex2["text"]}}
    a, d = ec2["spec_over_B_adam"], ex2["damped_step_cost"]
    res["summary"] = [
        "H-EC2a %s (spec/B Adam-step median ratio [2,R,1] %s; [1,1] %s)" % (
            ec2["H-EC2a"]["verdict"], ", ".join(f"{c} {r:.3f}" for c, r in a["[2,R,1]"].items()),
            ", ".join(f"{c} {r:.3f}" for c, r in a["[1,1]"].items())),
        "EX2 t_tol column %s; Adam step spec_hat_n/B %.3f/%.3f ms" % (ex2["t_tol_counts"], d["spec_ms"], d["B_ms"])]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return dict(res["tables"])
