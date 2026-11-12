"""EX1 = EC1-RBF (former run_ex1.py scan/main, ex1_cells.py): RBF-w scan per target, control RBF c=1 against the
stored EC1 run, censored cells against the stored EC1 pairs (spec sides frozen in EC1-all.json, never re-run),
dense n (spec side: EC1 cache or ec1 dense_record; RBF-w side: c re-selected at every n), sign test over data seeds
(A-47 n1). Numerics and labels verbatim.
"""
from __future__ import annotations

from ....common.formatting import binom_upper

import math

from minimal_kan.baselines import kan2_rbf

from ..ec1 import _cell as G
from ..ec1 import _classify as D
from ..ec1 import _pair as PR
from . import _rbfw as X

TARGETS = ["f2:0.01", "f2:0.001", "ET:0.5,3", "ET:1,5", "EP:2,7", "TE:20", "es3b", "es3a:0.01", "es3c", "es3d"]
SIDES = ("spec+0.05", "spec-0.05", "spec_hat", "spec_hat_n")
HATN = ("ET", "EP", "TE")                    # former ec1_dense.HATN (family prefixes)


def setup(ts):
    T = G.target(ts)
    tf, tt = G.grids_for(T)
    tv = X.val_grid(T)
    X.check_grids(tv, tf, tt)
    return T, tf, tv, tt


def scan(ts, seed=None, grid=X.CG, S=None):
    T, tf, tv, tt = S or setup(ts)
    lv = sorted(set(G.LEVELS) | set(G.AUX))
    return [r for r in (X.record(T, L, tf, tv, tt, L not in G.LEVELS, seed, grid=grid) for L in lv) if r]


def summarize(recs, T):
    return PR.summarize(recs, "RBFw", T)


def summarize_n(recs, T):
    return PR.seed_median([summarize([r for r in recs if r.get("seed") == q], T) for q in PR.SEEDS])


def control(ts, ec1_pair, S=None):
    """RBF c=1 by this code vs the stored EC1 RBF record at N=16 (former assert rel < 1e-9)."""
    T, tf, tv, tt = S or setup(ts)
    r1 = next(r for r in ec1_pair["records"] if r["N"] == 16 and not r["aux"])
    e1 = G.cell(kan2_rbf(16, T["a"], T["b"]), T, tf, tt)["E"]
    return dict(target=ts, E=e1, E_ec1=r1["E"], rel=abs(e1 / r1["E"] - 1))


def sign_pair(ps, px):
    """one-sided sign test N_s < N_x paired by data seed (A-45 M3); ties dropped; <5 untied -> untestable."""
    def inf(v):
        return math.inf if v is None else v
    w, lo = sum(inf(a) < inf(b) for a, b in zip(ps, px)), sum(inf(a) > inf(b) for a, b in zip(ps, px))
    n = w + lo
    p = binom_upper(w, n) if n >= 5 else None
    return dict(wins=w, losses=lo, p=p, testable=p is not None, pairs=[list(z) for z in zip(ps, px)])


def sign_cell(a, b):
    ps, px = a["per_seed"], b.get("per_seed")
    assert px is not None and len(px) == len(ps), "A-47 n1: RBF-w per data seed required (Sxn)"
    return dict(sign_pair(ps, px), paired="data seed")


def role(ts, s, k):
    f = ts.split(":")[0]
    if f not in ("f2",) + HATN or k not in D.HTAU or (s == "spec_hat" and f in HATN):
        return "A-4"
    return "hyp"


def cells(ts, Sx, P1, Sxn=None, dense=None, S=None):
    """Censored cells of target ts. ``dense(e, a, b) -> [d_s, d_x]`` gives the dense-n pair of a cell in the band;
    default: recompute (former ex1_cells.cells)."""
    out = []
    for s in SIDES:
        pr = P1.get((ts, s))
        if pr is None:
            continue
        Sb = Sxn if s == "spec_hat_n" and Sxn else Sx
        for k, a in pr["summary"].items():
            b = Sb[k]
            e = dict(target=ts, spec=s, X="RBFw", metric=k, role=role(ts, s, k), N_s=a["N_tol"], N_x=b["N_tol"],
                     outcome=D.censor(a["N_tol"], b["N_tol"]), excl=None,
                     outcome_strict=D.censor(a["N_tol_strict"], b["N_tol_strict"]),
                     fu=[a["forced_unreached"], b["forced_unreached"]], ill=[a["ill_cond"], b["ill_cond"]])
            if all(e["fu"]):
                e["excl"] = "both_fu"
            elif any(e["ill"]) and e["outcome"] != e["outcome_strict"]:
                e["excl"] = "ill_cond_rule"
            Ns, Nx = a["N_tol"], b["N_tol"]
            if e["role"] == "hyp" and not e["excl"] and Ns and Nx and D.BAND[0] <= Nx / Ns <= D.BAND[1]:
                d = (dense or _dense)(e, a, b, pr, S or setup(ts))
                e.update(dense=d, outcome_scan=e["outcome"], outcome=D.censor(*d))
            if "per_seed" in a:
                e["sign"] = sign_cell(a, b)
            out.append(e)
    return out


def _dense(e, a, b, pr, S):
    T, tf, tv, tt = S
    ts, s = e["target"], e["spec"]
    key, tau = e["metric"].split("@")[0], float(e["metric"].split("@")[1])
    cache, kind, dl = pr.setdefault("dense_n", {}), G.KIND[s], G.DLT.get(s, 0.)

    def fit(_ts, _par, M, seed):                       # former ec1_dense.fitter on the stored EC1 pair
        dk = "%d:%s" % (M, seed)
        if dk not in cache:
            cache[dk] = D.dense_record(T, tf, tt, kind, dl, pr["records"], M, seed)
        return cache[dk]

    def fx(M, q=None):
        return X.record(T, M, tf, tv, tt, True, seed=q)
    if "per_seed" in b:
        dx = PR.med([D.dense(lambda M, q=q: fx(M, q), key, tau, G.LEVELS, N) for q, N in zip(PR.SEEDS, b["per_seed"])])
    else:
        dx = D.dense(fx, key, tau, G.LEVELS, b["N_tol"])
    return [D.dn(fit, ts, s, a, key, tau, G.LEVELS), dx]
