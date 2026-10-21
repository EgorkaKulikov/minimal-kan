"""T-ML-3 pilot: admission analysis per ladder stage (protocol T-ML-3 p5-ladder / p6 / p7).

Admission of a target at a stage: >= 80 % of its runs learned AND no cell 'not training'.
In the pilot (seeds 1-2) a cell = (target, width, variant) with 2 runs; 'not training' = 0 learned
(the N1 rule >= 6/10 needs 10 seeds; in the pilot the 80 % target rule is the operative one).
Pairs excluded by E_floor (p6-floor.json, excluded_from_admission) are dropped from admission.
Prints learned fractions, train/test RMSE medians vs E_floor. No hypothesis (pi) analysis.

Usage: python analyse_ladder.py raw/p6-pilot-L3-scaled.jsonl [raw/p6-pilot-L2-scaled.jsonl ...]
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = json.load(open(os.path.join(HERE, "raw", "p6-floor.json")))
EXCL = {(r["target"], r["variant"]) for r in FLOOR["rows"] if r["excluded_from_admission"]}
EF = {(r["target"], r["variant"]): r["E_floor_221"] for r in FLOOR["rows"]}


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("error"):
            rows.append({"id": r["id"], "error": r["error"]})
            continue
        tg, arch, v, s, tag = r["id"].split("|")
        res = r["result"]
        rows.append({"target": tg, "arch": arch, "variant": v, "seed": int(s), "tag": tag,
                     "learned": bool(res["learned"]), "diverged": bool(res["diverged"]),
                     "rmse_train": res["rmse_train"], "rmse_test": res["rmse_test"],
                     "clip": res["clip_train"]})
    return rows


def analyse(path):
    rows = load(path)
    errs = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    print(f"== {os.path.basename(path)}: {len(ok)} runs, {len(errs)} errors, "
          f"{sum(r['diverged'] for r in ok)} diverged")
    by_t = defaultdict(list)
    for r in ok:
        by_t[r["target"]].append(r)
    out = {}
    for tg, rs in by_t.items():
        adm_rs = [r for r in rs if (tg, r["variant"]) not in EXCL]
        cells = defaultdict(list)
        for r in adm_rs:
            cells[(r["arch"], r["variant"])].append(r)
        not_training = sorted(k for k, c in cells.items() if not any(x["learned"] for x in c))
        n_l = sum(r["learned"] for r in adm_rs)
        frac = n_l / len(adm_rs) if adm_rs else 0.0
        admitted = frac >= 0.8 and not not_training
        out[tg] = {"learned": n_l, "n": len(adm_rs), "frac": frac, "admitted": admitted,
                   "not_training_cells": len(not_training), "cells": len(cells),
                   "per_cell": {f"{a}|{v}": {"learned": sum(x["learned"] for x in c), "n": len(c),
                                            "train_med": st.median(x["rmse_train"] for x in c),
                                            "test_med": st.median(x["rmse_test"] for x in c),
                                            "E_floor": EF.get((tg, v))}
                                for (a, v), c in sorted(cells.items())}}
        print(f"  {tg:12s} learned {n_l}/{len(adm_rs)} ({100*frac:.0f} %), "
              f"'not training' cells {len(not_training)}/{len(cells)}, admitted={admitted}")
        for (arch, v), c in sorted(cells.items()):
            tr = st.median(x["rmse_train"] for x in c)
            te = st.median(x["rmse_test"] for x in c)
            print(f"     {arch} {v:7s} learned {sum(x['learned'] for x in c)}/{len(c)} "
                  f"train {tr:.2e} test {te:.2e} E_floor {EF.get((tg, v), float('nan')):.2e}")
    n_adm = sum(v["admitted"] for v in out.values())
    print(f"  admitted targets: {n_adm} (rule: >= 2 for H3)")
    return out


if __name__ == "__main__":
    res = {os.path.basename(p): analyse(p) for p in sys.argv[1:]}
    json.dump(res, open(os.path.join(HERE, "raw", "ladder-analysis.json"), "w"), indent=1)
