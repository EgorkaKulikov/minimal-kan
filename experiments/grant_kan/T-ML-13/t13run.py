"""T-ML-13 driver. Usage:
  python t13run.py targets                     # write raw/T13_targets.json (frequencies, lattice check)
  python t13run.py A <cell> [--tag pilot]      # phase A: space selection (lr 1e-2) + lr evaluation
  python t13run.py lr [--tag pilot]            # choose one lr for all methods from phase-A files
  python t13run.py B <cell> [--tag pilot] [--seeds 1,2]   # phase B: B, lambda selection + main runs
Rows are appended to raw/<tag>_<cell>.jsonl; state to raw/<tag>_<cell>_state.json.
Hypothesis outcomes are NOT computed here (analysis is a separate, later step).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t13core as T          # noqa: E402
import t13select as S        # noqa: E402

torch.set_num_threads(1)
RAW = os.path.join(HERE, "raw")
os.makedirs(RAW, exist_ok=True)

CELLS = {
    "s_mid-edge": {"target": "s_mid", "widths": [1, 1], "K": 25, "hyp": True},
    "a1-21": {"target": "a1", "widths": [2, 1], "K": 25, "hyp": True},
    "a1-251": {"target": "a1", "widths": [2, 5, 1], "K": 12, "hyp": True},
}
for nm in ("s_low", "s_high", "d_low", "d_mid", "d_high"):
    CELLS[f"{nm}-edge"] = {"target": nm, "widths": [1, 1], "K": 25, "hyp": True}
for nm in ("a2", "a3"):
    CELLS[f"{nm}-21"] = {"target": nm, "widths": [2, 1], "K": 25, "hyp": True}
    CELLS[f"{nm}-251"] = {"target": nm, "widths": [2, 5, 1], "K": 12, "hyp": True}
for nm in ("R", "k"):
    CELLS[f"{nm}-edge"] = {"target": nm, "widths": [1, 1], "K": 25, "hyp": False}
CELLS["a4-21"] = {"target": "a4", "widths": [2, 1], "K": 25, "hyp": False}
CELLS["a4-251"] = {"target": "a4", "widths": [2, 5, 1], "K": 12, "hyp": False}
for nm in ("a1", "a2", "a3"):   # p2 M5: drift along one coordinate, [2,1], descriptive
    CELLS[f"{nm}-21-one"] = {"target": nm, "widths": [2, 1], "K": 25, "hyp": False, "drift": "one"}
PILOT = ("s_mid-edge", "a1-21", "a1-251")
LR_GRID = (3e-3, 1e-2)
LR_SPACE = 1e-2


def cell_obj(name):
    c = dict(CELLS[name])
    c["tasks"] = lambda s, t=c["target"], d=c.get("drift", "diag"): T.make_tasks(t, s, drift=d)
    return c


def jdump(x):
    if isinstance(x, dict):
        return {str(k): jdump(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jdump(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jdump(v) for v in x.tolist()]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def logger(path):
    def log(row):
        row = dict(row)
        row["time"] = time.time()
        with open(path, "a") as f:
            f.write(json.dumps(jdump(row)) + "\n")
    return log


def cmd_targets():
    W = T.omegas()
    gs = T.lattice_gammas()
    dist = {k: min(abs(w - g) / w for g in gs) for k, w in W.items()}
    out = {"omegas": W, "min_rel_dist_to_lattice": dist, "nominal": T.NOMINAL,
           "ok": all(d >= 0.05 for d in dist.values()) and
           all(abs(W[k] / n - 1) <= 0.2 for k, n in zip(("low", "mid", "high"), T.NOMINAL))}
    with open(os.path.join(RAW, "T13_targets.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))
    assert out["ok"]


def cmd_A(cell, tag):
    c = cell_obj(cell)
    log = logger(os.path.join(RAW, f"{tag}_{cell}.jsonl"))
    t0 = time.time()
    state = {"cell": cell, "spaces": {}}
    for m in S.KAN_METHODS + ("mlp",):
        r = S.select_space(m, c, LR_SPACE, 1, log)
        state["spaces"][m] = {"cfg": r["cfg"], "crit": r["crit"], "K_eff": r["K_eff"]}
    r = S.select_space("phi_hat", c, LR_SPACE, 4, log)
    state["spaces"]["ms_oracle"] = {"cfg": r["cfg"], "crit": r["crit"], "K_eff": r["K_eff"]}
    state["t_space"] = time.time() - t0
    # lr evaluation: naive, task 1, seeds 1-2, validation only
    lrv = {}
    for lr in LR_GRID:
        vals = []
        for m in S.KAN_METHODS + ("mlp",):
            crit, _ = S._median_crit(m, state["spaces"][m]["cfg"], c, lr, 1, seeds=(1, 2))
            vals.append(crit)
            log({"stage": "lr", "method": m, "lr": lr, "crit": crit})
        lrv[str(lr)] = vals
    state["lr_eval"] = lrv
    state["t_A"] = time.time() - t0
    with open(os.path.join(RAW, f"{tag}_{cell}_state.json"), "w") as f:
        json.dump(jdump(state), f, indent=1)


def cmd_lr(tag, cells):
    allv = {str(lr): [] for lr in LR_GRID}
    for cell in cells:
        st = json.load(open(os.path.join(RAW, f"{tag}_{cell}_state.json")))
        for lr, v in st["lr_eval"].items():
            allv[lr] += [float(x) for x in v]
    med = {lr: float(np.median(v)) for lr, v in allv.items()}
    lr = float(min(med, key=lambda k: (med[k], -float(k))))
    out = {"lr": lr, "median_val_log10_rmse": med}
    json.dump(out, open(os.path.join(RAW, f"{tag}_lr.json"), "w"), indent=1)
    print(json.dumps(out))


def cmd_B(cell, tag, seeds):
    c = cell_obj(cell)
    log = logger(os.path.join(RAW, f"{tag}_{cell}.jsonl"))
    st_path = os.path.join(RAW, f"{tag}_{cell}_state.json")
    st = json.load(open(st_path))
    lr_file = os.path.join(RAW, f"{tag}_lr.json")
    if not os.path.exists(lr_file):   # full run: lr chosen in the pilot (p3 minor 5)
        lr_file = os.path.join(RAW, "pilot_lr.json")
    lr = json.load(open(lr_file))["lr"]
    sp = {m: v["cfg"] for m, v in st["spaces"].items()}
    t0 = time.time()
    if lr != LR_SPACE:   # p3 minor 5: space selection repeated at the chosen lr
        for m in S.KAN_METHODS + ("mlp",):
            sp[m] = S.select_space(m, c, lr, 1, log)["cfg"]
        sp["ms_oracle"] = S.select_space("phi_hat", c, lr, 4, log)["cfg"]
    Bsel, Lsel = {}, {}
    for m in S.GLOBAL + ("phi_hat",) + S.LOCAL:
        Bsel[m] = S.select_buffer(m, sp[m], c, lr, log)
    for m in S.GLOBAL:
        Lsel[m] = S.select_lambda(m, sp[m], c, lr, log)
    st.update({"lr": lr, "spaces_used": sp, "buffer": Bsel, "lambda": Lsel,
               "t_sel_BL": time.time() - t0})
    json.dump(jdump(st), open(st_path, "w"), indent=1)
    variants = [("phi_hat", "naive"), ("phi_hat", "replay"), ("ms_oracle", "naive"),
                ("B", "naive"), ("B", "replay"), ("bspl3", "naive"), ("bspl3", "replay")]
    variants += [(m, v) for m in S.GLOBAL for v in ("naive", "replay", "ewc")]
    t1 = time.time()
    for s in seeds:
        tasks = c["tasks"](s)
        for m, v in variants:
            meth = "phi_hat" if m == "ms_oracle" else m
            fac = S.model_factory(meth, sp[m], c["widths"], c["K"])
            B = Bsel[meth]["B"] if v == "replay" else 0
            lam = Lsel[meth]["lam"] if v == "ewc" else 0.0
            ts = time.time()
            seq = T.run_sequence(fac, tasks, lr, v, B=B, lam=lam, seed=s)
            log({"stage": "main", "method": m, "variant": v, "seed": s, "B": B, "lam": lam,
                 "R": seq["R"], "Rval": seq["Rval"], "diverged": seq["diverged"],
                 "n_params": seq["n_params"], "metrics": T.metrics(seq["R"]),
                 "sec": time.time() - ts})
    if c["widths"] == [1, 1] and tag != "pilot":   # p2 M2/M6: buffer 10, descriptive, seeds 1-3
        for s in [x for x in seeds if x <= 3]:
            tasks = c["tasks"](s)
            for m in ("phi_hat", "B", "bspl3") + S.GLOBAL:
                fac = S.model_factory(m, sp[m], c["widths"], c["K"])
                ts = time.time()
                seq = T.run_sequence(fac, tasks, lr, "replay", B=10, lam=0.0, seed=s)
                log({"stage": "buffer10", "method": m, "variant": "replay", "seed": s, "B": 10,
                     "lam": 0.0, "R": seq["R"], "Rval": seq["Rval"], "diverged": seq["diverged"],
                     "n_params": seq["n_params"], "metrics": T.metrics(seq["R"]),
                     "sec": time.time() - ts})
    st["t_main"] = time.time() - t1
    st["n_main_seeds"] = len(seeds)
    json.dump(jdump(st), open(st_path, "w"), indent=1)


def cmd_D(cell, tag):
    """Rule 12 (p2 m1): doubled number of steps on seeds 1-3 for the 15 hypothesis variants."""
    c = cell_obj(cell)
    if not c["hyp"]:
        return
    log = logger(os.path.join(RAW, f"{tag}_{cell}.jsonl"))
    st_path = os.path.join(RAW, f"{tag}_{cell}_state.json")
    st = json.load(open(st_path))
    lr, sp, Bsel, Lsel = st["lr"], st["spaces_used"], st["buffer"], st["lambda"]
    variants = [("phi_hat", "naive"), ("B", "naive"), ("bspl3", "naive")]
    variants += [(m, "naive") for m in S.GLOBAL]
    variants += [(m, v) for m in S.GLOBAL for v in ("replay", "ewc")]
    assert len(variants) == 15
    t1 = time.time()
    for s in (1, 2, 3):
        tasks = c["tasks"](s)
        for m, v in variants:
            fac = S.model_factory(m, sp[m], c["widths"], c["K"])
            B = Bsel[m]["B"] if v == "replay" else 0
            lam = Lsel[m]["lam"] if v == "ewc" else 0.0
            ts = time.time()
            seq = T.run_sequence(fac, tasks, lr, v, B=B, lam=lam, seed=s, steps=2 * T.STEPS)
            log({"stage": "double", "method": m, "variant": v, "seed": s, "B": B, "lam": lam,
                 "R": seq["R"], "Rval": seq["Rval"], "diverged": seq["diverged"],
                 "n_params": seq["n_params"], "metrics": T.metrics(seq["R"]),
                 "sec": time.time() - ts})
    st["t_double"] = time.time() - t1
    json.dump(jdump(st), open(st_path, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cell", nargs="?")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--seeds", default="1,2")
    a = ap.parse_args()
    if a.cmd == "targets":
        cmd_targets()
    elif a.cmd == "A":
        cmd_A(a.cell, a.tag)
    elif a.cmd == "lr":
        cmd_lr(a.tag, PILOT if a.tag == "pilot" else list(CELLS))
    elif a.cmd == "B":
        cmd_B(a.cell, a.tag, [int(x) for x in a.seeds.split(",")])
    elif a.cmd == "D":
        cmd_D(a.cell, a.tag)
    elif a.cmd == "cells":
        print(" ".join(CELLS))
