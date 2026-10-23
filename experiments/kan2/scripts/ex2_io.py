# -*- coding: utf-8 -*-
"""EX2 I/O (split from run_ex2.py, files <=5 KB): repro stamp; N_tol (A-28, strict) of EC1-all/EX1-all for the target."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json, subprocess, sys
from pathlib import Path
S0 = Path(__file__).resolve().parent
RAW, REPO = _P.RAW, _P.REPO
FILES = ["experiments/kan2/scripts/%s.py" % m for m in
         "run_ex2 ex2_common ex2_interp ex2_io ex1_rbfw run_ec2 ec2_nets es2_stlsq stlsq_select".split()]


def stamp(cmd, seeds):
    r = subprocess.run([sys.executable, str(REPO / "tools/repro_stamp.py"), "--json", "--packages", "torch,numpy",
                        "--seeds", seeds, "--command", cmd, "--files", *FILES], cwd=REPO, capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"error": r.stderr[-500:]}


def ntol(ts):
    out = {}
    for f in ("EC1-all.json", "EX1-all.json"):
        for q in (json.load(open(RAW / f))["pairs"] if (RAW / f).exists() else []):
            if q["target"] == ts:
                out[q["par"]] = {k: [v["N_tol"], v["N_tol_strict"]] for k, v in q["summary"].items()
                                 if k in ("E@0.0001", "E@1e-06")}
    return out
