# -*- coding: utf-8 -*-
"""EX1 cells (split from run_ex1.py, files <=5 KB): EC1 censoring vs RBF-w, both_fu, ill_cond rule
m2-r3, dense n (spec: ec1_dense.fitter in memory; RBF-w: c re-selected at every n), sign test over data seeds."""
import math
import ec1_common as G
import ec1_dense as D
import ec1_util as U
import ex1_rbfw as X
from run_ec1 import KIND, DLT
SIDES = ("spec+0.05", "spec-0.05", "spec_hat", "spec_hat_n")


def sign_pair(ps, px):
    """one-sided sign test N_s < N_x paired by data seed (A-45 M3); ties dropped; <5 untied -> untestable (p None)."""
    I = lambda v: math.inf if v is None else v                # noqa: E731
    w, lo = sum(I(a) < I(b) for a, b in zip(ps, px)), sum(I(a) > I(b) for a, b in zip(ps, px))
    n = w + lo
    p = sum(math.comb(n, k) for k in range(w, n + 1)) / 2 ** n if n >= 5 else None
    return dict(wins=w, losses=lo, p=p, testable=p is not None, pairs=[list(z) for z in zip(ps, px)])


def sign_p(ps, nx):
    """legacy (ex12_smoke, synthetic contrast only): against a constant; NOT used in cells (A-47 n1)."""
    return sign_pair(ps, [nx] * len(ps))


def sign_cell(a, b):
    """A-47 n1: theta-hat_n cell, pairs of the same data seed q: (theta_n(q), RBF-w_n(q)), RBF-w_n with c on noisy
    validation of seed q (M3); never against the seed median of RBF-w."""
    ps, px = a["per_seed"], b.get("per_seed")
    assert px is not None and len(px) == len(ps), "A-47 n1: RBF-w per data seed required (Sxn)"
    return dict(sign_pair(ps, px), paired="data seed")


def role(ts, s, k):
    f = ts.split(":")[0]
    if f not in ("f2",) + D.HATN or k not in D.HTAU or (s == "spec_hat" and f in D.HATN):
        return "A-4"
    return "hyp"


def cells(ts, T, tf, tv, tt, Sx, P1, Sxn=None):
    ctx, out = {}, []
    fx = lambda M: X.record(T, M, tf, tv, tt, True)      # noqa: E731
    fxn = lambda M, q: X.record(T, M, tf, tv, tt, True, seed=q)  # noqa: E731
    for s in SIDES:
        pr = P1.get((ts, s))
        if pr is not None:
            ctx[(ts, s)] = (T, tf, tt, KIND[s], DLT.get(s, 0.), pr, None)
    fit = D.fitter(ctx, G)
    for (_, s), c in ctx.items():
        Sb = Sxn if s == "spec_hat_n" and Sxn else Sx           # A-45 (M3): noisy-validation RBF-w per data seed
        for k, a in c[5]["summary"].items():
            b = Sb[k]
            e = dict(target=ts, spec=s, X="RBFw", metric=k, role=role(ts, s, k), N_s=a["N_tol"], N_x=b["N_tol"],
                     outcome=U.censor(a["N_tol"], b["N_tol"]), excl=None,
                     outcome_strict=U.censor(a["N_tol_strict"], b["N_tol_strict"]),
                     fu=[a["forced_unreached"], b["forced_unreached"]], ill=[a["ill_cond"], b["ill_cond"]])
            if all(e["fu"]):
                e["excl"] = "both_fu"
            elif any(e["ill"]) and e["outcome"] != e["outcome_strict"]:
                e["excl"] = "ill_cond_rule"
            Ns, Nx = a["N_tol"], b["N_tol"]
            if e["role"] == "hyp" and not e["excl"] and Ns and Nx and D.BAND[0] <= Nx / Ns <= D.BAND[1]:
                key, tau = k.split("@")[0], float(k.split("@")[1])
                dx = (D.med([D.dense(lambda M, q=q: fxn(M, q), key, tau, G.LEVELS, N) for q, N in
                             zip(D.SEEDS, b["per_seed"])]) if "per_seed" in b else D.dense(fx, key, tau, G.LEVELS, Nx))
                d = [D.dn(fit, ts, s, a, key, tau, G.LEVELS), dx]
                e.update(dense=d, outcome_scan=e["outcome"], outcome=U.censor(*d))
            if "per_seed" in a:
                e["sign"] = sign_cell(a, b)                      # A-47 n1: pairs of the same data seed
            out.append(e)
    return out
