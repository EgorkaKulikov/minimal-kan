"""Mode L of protocol T-ML-12 (r9 scheme, r11 amendments): equal 10 + 6 selection, final refits,
P-sweep with stop rule.

Selection (T-ML-12b-p9): for budget P, N_tr = max(800, 3P) training and N_va = max(200, P)
validation points, data seeds 101-103; the criterion of a configuration is the median over the
three seeds of the validation RMSE of the least-squares fit. Stage 1 = 10 configurations of the
method's axis, stage 2 = winner x MULT (6); the chosen configuration is the best of the 16.
K_eff = number of admissible configurations with distinct criterion values (relative 1e-8): two
configurations spanning the same space give the same least-squares fit, so this counts the
spaces that are really different. Several variables: one cyclic coordinatewise pass (stage 1 with
a common configuration, then for each coordinate stage 1 + stage 2 of that coordinate) - an
implementation choice, identical for all methods.
Final: refit on N_tr + N_va points of data seeds 1..10, test RMSE on a uniform grid of
max(2000, 4P) points. Conditioning (r10/r11, finding N1): the one reported metric is cond2_nz =
s_1 / s_r of the centred design after dropping columns identically zero on the training sample,
r = number of kept columns minus the number of edges whose span contains the constants. It is
printed only and never censors a method or a cell. Every method, Chebyshev included, is computed
on the whole declared P grid (r11, finding NB1: no K <= sqrt(N) restriction).
r12 (plan-critique-protocols-11, M-B): every least-squares solve of mode L uses one declared
relative cutoff RCOND for the singular values (numpy.linalg.lstsq rcond), identical for all methods
and all nodes; the rank and the number of columns are written for every final fit (rank / K printed).
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from minimal_kan.bench.grant_bench import additive12 as A
from minimal_kan.bench.grant_bench import edges12 as E
from minimal_kan.bench.grant_bench import modeL12_cfg as C
from minimal_kan.bench.grant_bench import targets12 as T

SEL_SEEDS = (101, 102, 103)
FINAL_SEEDS = tuple(range(1, 11))
GRID_1D = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536)
# r11 (finding NM4): one P_max per architecture, aligned with protocol T-ML-12-p11 and the budget:
# [1,1] -> 1536; [2,1] -> 3072 (= 1536 per coordinate, the same per-edge grid as [1,1]).
P_MAX = {1: 1536, 2: 3072}
# r12 (M-B): one declared relative singular-value cutoff for all methods and all nodes. 1e-12 equals
# numpy's default eps*max(M, N) at the top [1,1] node (M = 4608 = n_tr(1536)), but unlike the default
# it does not drift with the design size along the P grid (the default would go from 1.8e-13 at P = 8 to
# 2.0e-12 at the top [2,1] node), so a change of the Chebyshev truncation along P is not an artefact of rcond.
RCOND = 1e-12


def p_grid(dim: int) -> List[int]:
    g = [P * dim for P in GRID_1D]
    assert g[-1] == P_MAX[dim]
    return g


def node_at_or_above(p: float, dim: int) -> Optional[int]:
    """m1: the nearest grid node >= P_eps (the model that is actually built); None if censored."""
    if not math.isfinite(p):
        return None
    return next((P for P in p_grid(dim) if P >= p - 1e-9 * p), None)


def n_tr(P: int) -> int:
    return max(800, 3 * P)


def n_va(P: int) -> int:
    return max(200, P)


def test_points(dim: int, n: int) -> np.ndarray:
    if dim == 1:
        return np.linspace(-1.0, 1.0, n)[:, None]
    m = int(math.ceil(math.sqrt(n)))
    g = np.linspace(-1.0, 1.0, m)
    a, b = np.meshgrid(g, g, indexing="ij")
    return np.stack([a.ravel(), b.ravel()], axis=1)


def fit(cfgs: Sequence[Dict], K: int, X: np.ndarray, y: np.ndarray, cond: bool = True,
        rcond: Optional[float] = None):
    """Least squares as additive12.fit; also returns cond2 of the centred design (kept in the raw
    rows for audit only) and cond2_nz (structurally zero columns removed), the one reported metric.
    ``rcond=None`` keeps numpy's default (used by the exploratory scouts, behaviour unchanged); mode L
    of T-ML-12 always passes the declared ``RCOND`` (r12, M-B)."""
    specs = [C.to_spec(c, K) for c in cfgs]
    t0 = time.perf_counter()
    Ad, cs = A.design(specs, X)
    ym = float(np.mean(y))
    coef, _, rank, sv = np.linalg.lstsq(Ad, y - ym, rcond=rcond)
    f = A.Fit(list(specs), coef, ym, cs, int(rank), A.n_params(specs), time.perf_counter() - t0)
    f.n_cols = int(Ad.shape[1])
    if not cond:
        return f, None, None
    r = Ad.shape[1] - sum(1 for s in specs if A.has_const(s))
    c2 = float(sv[0] / sv[r - 1]) if r >= 1 and sv[r - 1] > 0 else math.inf
    return f, c2, _cond_nz(specs, X, r)


def _cond_nz(specs, X, r_full) -> float:
    """cond2 after dropping columns identically zero on the training sample (a domain margin can
    put whole basis functions outside the data: such columns do not enter the fit at all)."""
    blocks, nconst = [], 0
    for i, s in enumerate(specs):
        F = E.features(s, X[:, i])
        keep = np.any(np.abs(F) > 0.0, axis=0)
        F = F[:, keep]
        blocks.append(F - F.mean(axis=0))
        nconst += 1 if A.has_const(s) else 0
    Ad = np.hstack(blocks)
    sv = np.linalg.svd(Ad, compute_uv=False)
    r = Ad.shape[1] - nconst
    return float(sv[0] / sv[r - 1]) if r >= 1 and sv[r - 1] > 0 else math.inf


def _val(cfgs, K, data) -> float:
    errs = []
    for (Xtr, ytr, Xva, yva) in data:
        try:
            f = fit(cfgs, K, Xtr, ytr, cond=False, rcond=RCOND)[0]
            e = A.errors(f, Xva, yva)["rmse"]
        except (np.linalg.LinAlgError, ValueError, RuntimeError, FloatingPointError):
            e = math.nan
        errs.append(e if math.isfinite(e) else math.inf)
    return float(np.median(errs))


def _stage(method, cands, cur, i, K, data, log):
    best = None
    for c in cands:
        if not C.admissible(c, K):
            log.append({"cfg": C.describe(c), "coord": i, "val": None, "admissible": False})
            continue
        trial = list(cur)
        trial[i] = c
        v = _val(trial, K, data)
        log.append({"cfg": C.describe(c), "coord": i, "val": v, "admissible": True,
                    "mult": c.get("delta", None)})
        if best is None or v < best[0]:
            best = (v, c)
    return best


def select(method: str, name: str, P: int) -> Optional[Dict]:
    """Equal 10 + 6 selection of one method at budget P; None if no admissible configuration."""
    tgt = T.get(name)
    K = C.K_for_budget(method, P, tgt.dim)
    if K is None:
        return None
    t0 = time.perf_counter()
    data = []
    for s in SEL_SEEDS:
        Xtr, ytr = T.sample(name, n_tr(P), 1000 * s + 1)
        Xva, yva = T.sample(name, n_va(P), 1000 * s + 2)
        data.append((Xtr, ytr, Xva, yva))
    log: List[Dict] = []
    s1 = C.stage1(method)
    if tgt.dim == 1:
        b1 = _stage(method, s1, [s1[0]], 0, K, data, log)
        if b1 is None:
            return None
        b2 = _stage(method, C.stage2(method, b1[1]), [b1[1]], 0, K, data, log)
        best = min([b1] + ([b2] if b2 else []), key=lambda x: x[0])
        chosen = [best[1]]
        crit = best[0]
    else:                                       # one cyclic coordinatewise pass
        common = None
        for c in s1:
            if C.admissible(c, K):
                v = _val([c] * tgt.dim, K, data)
                log.append({"cfg": C.describe(c), "coord": "all", "val": v, "admissible": True})
                if common is None or v < common[0]:
                    common = (v, c)
        if common is None:
            return None
        chosen, crit = [common[1]] * tgt.dim, common[0]
        for i in range(tgt.dim):
            b1 = _stage(method, s1, chosen, i, K, data, log)
            b2 = _stage(method, C.stage2(method, b1[1]), chosen, i, K, data, log) if b1 else None
            for b in (b1, b2):
                if b and b[0] < crit:
                    crit = b[0]
                    chosen = list(chosen)
                    chosen[i] = b[1]
    vals = sorted({round(math.log10(e["val"]), 8) for e in log
                   if e.get("admissible") and e["val"] is not None and math.isfinite(e["val"])
                   and e["val"] > 0})
    return {"K": K, "chosen": chosen, "chosen_desc": [C.describe(c) for c in chosen],
            "val": crit, "K_eff": len(vals), "n_admissible": sum(1 for e in log if e["admissible"]),
            "n_solves": 3 * sum(1 for e in log if e["admissible"]),
            "t_select": time.perf_counter() - t0, "log": log}


def final(name: str, P: int, sel: Dict, seeds: Sequence[int] = FINAL_SEEDS,
          extra: Optional[Callable] = None) -> List[Dict]:
    """Final refits. ``extra`` (T-ML-12L-p1, region12.extra_for) adds fields computed from the same fit
    and test grid; with ``extra=None`` (default) the rows are exactly as in r13."""
    tgt = T.get(name)
    Xte = test_points(tgt.dim, max(2000, 4 * P))
    yte = tgt(Xte)
    out = []
    for s in seeds:
        X, y = T.sample(name, n_tr(P) + n_va(P), 1000 * s + 1)
        try:
            f, cond, cond_nz = fit(sel["chosen"], sel["K"], X, y, rcond=RCOND)
            e = A.errors(f, Xte, yte)
        except (np.linalg.LinAlgError, ValueError, RuntimeError, FloatingPointError) as ex:
            out.append({"seed": s, "status": f"fail: {type(ex).__name__}"})
            continue
        row = {"seed": s, "P": f.P, "rmse": e["rmse"], "max": e["max"], "cond2": cond,
               "cond2_nz": cond_nz, "rank": f.rank, "n_cols": f.n_cols,
               "rank_frac": f.rank / f.n_cols, "rcond": RCOND,          # r12 (M-B)
               "t_fit": f.t_lsq, "status": "ok"}
        if extra is not None:
            # T-ML-12L-p2 (m4): outside the fit's try, so one seed gives exactly one row; an error of the
            # addendum is recorded in the row and never turns an ok fit into a second (fail) row.
            try:
                row.update(extra(f, Xte, yte))
            except Exception as ex:                      # noqa: BLE001 (addendum must not alter H12 rows)
                row["region_error"] = type(ex).__name__
        out.append(row)
    return out


def counts(r: Dict, eps: float) -> bool:
    """r10 (finding N1): a final row counts for P_eps iff the fit is ok, finite and rmse <= eps.
    cond2_nz is printed (stability, section 4.11 item 5) but never censors a method."""
    return r.get("status") == "ok" and math.isfinite(r["rmse"]) and r["rmse"] <= eps


def sweep_state(computed: Sequence[int], history: List[List[Dict]], dim: int,
                eps: float = 1e-5) -> str:
    """r12 (M-A): state of a (target, method) sweep from its computed nodes (increasing P, the
    grid prefix) and their final rows. 'complete': the last grid node was computed; 'stopped': the
    declared stop rule held at the last three computed nodes; otherwise 'partial' (crashed or killed),
    which is resumed by the driver and, if analysed, gets None for every missing grid node."""
    grid = p_grid(dim)
    if computed and computed[-1] == grid[-1]:
        return "complete"
    if holds_all(history, eps):
        return "stopped"
    return "partial"


def holds_all(history: List[List[Dict]], eps: float = 1e-5) -> bool:
    """Stop rule: eps holds at the last three computed nodes for every final seed."""
    if len(history) < 3:
        return False
    # stop when the RMSE holds for every final seed at the last three nodes (saves budget only)
    return all(node and all(r.get("status") == "ok" and r["rmse"] <= eps for r in node)
               for node in history[-3:])
