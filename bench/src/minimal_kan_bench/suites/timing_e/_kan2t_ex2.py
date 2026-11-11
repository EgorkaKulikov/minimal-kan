"""EX2-t part of the analysis kind ``kan2-step-time``: the time-to-accuracy column of EX2 (= EC5, damped
harmonic ET(1,5) on [0,4], [1,1]) of the former ``summarize_ex.py`` / ``ex_sum_lib.t_col`` (A-45 B1), from
the stored EX2-timing.json and the stored EX2 training records (checkpoints; read only, not retrained).

Per pair (special variant s, rival x): tau = 2 max(lower median E of s, of x); per seed the first checkpoint
with E <= tau gives s_adam t_A (Adam) or 3000 t_A + k t_L (LBFGS); lower median over seeds; outcome A-4 on
the two medians (WIN if x/s >= 2, LOSS if <= 0.5, else PARITY; one side unreached -> n/c).
"""
from __future__ import annotations

import math
import statistics as st
from collections import Counter
from typing import Any, Dict, List

INF = math.inf
SPEC, RIV = ("spec_hat_n", "spec+0.05", "spec-0.05"), ("B", "CB3", "CHEB", "RBFw")
ADAM = 3000


def v(x):
    return INF if x is None or (isinstance(x, float) and math.isnan(x)) else x


def a4(s, x) -> str:
    s, x = v(s), v(x)
    if s == INF and x == INF:
        return "n/c"
    r = INF if s == 0 else x / s
    return "WIN" if r >= 2 else "LOSS" if r <= .5 else "PARITY"


def med(z):
    z = sorted(v(x) for x in z)
    return z[(len(z) - 1) // 2] if z else None


def first_hit(rs, q, tau):
    return [next((c for c in r.get("checkpoints", []) if c[2] <= tau), None) for r in rs if r["variant"] == q]


def t_col(rs, s, x, tim):
    if not tim or s not in tim or x not in tim:
        return "no data", None, {}
    tau = 2 * max(med(r["E"] for r in rs if r["variant"] == q) for q in (s, x))
    if not math.isfinite(tau):
        return "n/c (failures)", tau, {}
    side = {}
    for q in (s, x):
        T, hits = tim[q], first_hit(rs, q, tau)
        side[q] = dict(t_tol=med(None if z is None else z[1] * T["med_t_adam"] if z[0] == "adam" else
                                 ADAM * T["med_t_adam"] + z[1] * T["med_t_lbfgs"] for z in hits),
                       adam_steps=med(None if z is None else z[1] if z[0] == "adam" else ADAM + z[1] for z in hits),
                       n_reached=sum(z is not None for z in hits))
    a, b = side[s]["t_tol"], side[x]["t_tol"]
    out = "n/c (nobody reached)" if a == INF and b == INF else "n/c (reachability)" if INF in (a, b) else a4(a, b)
    return out, tau, side


def rel(a, b) -> float:
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def analyse_ex2(records, train: List[Dict[str, Any]]) -> Dict[str, Any]:
    tim, meta = {}, None
    for r in records:
        if r.get("method_name") == "ex2t-step" and r.get("status") == "ok":
            m = dict(r["metrics"])
            meta = m.pop("run_meta")
            tim[r["factors"]["variant"]] = m
    stored_med = max(rel(st.median(t["t_adam"]), t["med_t_adam"]) for t in tim.values())
    stored_med = max([stored_med] + [rel(st.median(t["t_lbfgs"]), t["med_t_lbfgs"]) for t in tim.values()])
    # stored per-variant t_tol (former ex2_timing.py): s_adam t_A + k_L t_L over reached seeds of tau_t
    tt_rel = 0.0
    for q, t in tim.items():
        per = [r["s_adam"] * t["med_t_adam"] + r["k_lbfgs"] * t["med_t_lbfgs"] for r in train
               if r["variant"] == q and r.get("reached")]
        tt_rel = max([tt_rel, rel(st.median(per) if per else None, t["t_tol_median"])]
                     + [rel(a, b) for a, b in zip(per, t["t_tol"])] + [0.0 if len(per) == len(t["t_tol"]) else INF])
    cells, tl = [], {}
    for s in SPEC:
        for x in RIV:
            if not any(r["variant"] == s for r in train) or not any(r["variant"] == x for r in train):
                continue
            o, tl[s + "/" + x], side = t_col(train, s, x, tim)
            cells.append(dict(spec=s, X=x, t_tol=o, tau=tl[s + "/" + x], sides=side))
    counts = dict(Counter(c["t_tol"] for c in cells))
    line = "t_tol pairwise tau (A-45 B1): " + ", ".join(
        "%s %s" % (k, "%.3g" % x if x not in (None, INF) else x) for k, x in sorted(tl.items()))
    hb = next(c for c in cells if c["spec"] == "spec_hat_n" and c["X"] == "B")["sides"]
    step = dict(spec_ms=1e3 * tim["spec_hat_n"]["med_t_adam"], B_ms=1e3 * tim["B"]["med_t_adam"],
                adam_steps_spec=hb["spec_hat_n"]["adam_steps"], adam_steps_B=hb["B"]["adam_steps"])
    step["step_ratio"] = step["spec_ms"] / step["B_ms"]
    step["steps_ratio"] = step["adam_steps_spec"] / step["adam_steps_B"]
    text = "\n".join(["## EX2-t: ET(1,5) [1,1]; valid %s; others_after %s; torch threads %s" % (
        meta["valid"], meta["other_processes_after"], meta["torch_num_threads"]),
        "t_tol column (A-45 B1): %s" % counts, line]
        + ["  spec=%s X=%s t_tol=%s" % (c["spec"], c["X"], c["t_tol"]) for c in cells]
        + ["Adam step spec_hat_n %.3f ms vs B %.3f ms (x%.2g); Adam steps to tau %s vs %s (x%.3g)" % (
            step["spec_ms"], step["B_ms"], step["step_ratio"], step["adam_steps_spec"], step["adam_steps_B"],
            step["steps_ratio"])])
    return {"t_tol_counts": counts, "t_tol_cells": cells, "tau_pairwise": tl, "damped_step_cost": step,
            "stored_medians_max_rel": stored_med, "stored_t_tol_max_rel": tt_rel, "valid": meta["valid"],
            "line_tau": line, "text": text + "\n"}
