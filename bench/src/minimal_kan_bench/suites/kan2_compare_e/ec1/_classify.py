"""H-EC1 cell classification (former ec1_dense.py: fitter, dense, dn, role, classify, report; ec1_util.censor).
Numerics and labels verbatim."""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import _cell as G
from ._pair import SEEDS, med

HATN = ("ET", "EP", "TE")                       # family targets: noiseless theta-hat = control
CEIL, HYPX = ("RBF", "FOURIER"), ("B", "RBF")   # A-29 (b): class ceiling; H-EC1 competitors
BAND, HTAU = (1.5, 2.5), ("E@0.0001", "E@1e-06")


def censor(Ns, Nx, nmax=256):
    """Plan §1: WIN iff 2Ns<=Nmax and (X unreached or Nx>=2Ns); unreached X with 2Ns>Nmax or
    both unreached -> not_comparable; otherwise outcome by A-4 ('A-4')."""
    if Ns is None or 2 * Ns > nmax:
        return "not_comparable" if Nx is None else "A-4"
    return "WIN" if Nx is None or Nx >= 2 * Ns else "A-4"


def dense_record(T, tf, tt, kind, dl, records, M, seed):
    """Record at N=M (A-29 (d)); theta-hat: value of the nearest scan level above M (no new search)."""
    hat, th = kind.startswith("spec_hat"), T["th"] * (1 + dl)
    try:
        if hat:
            th = np.asarray(min((r for r in records if r["N"] >= M and r["n"] and not r["aux"]
                                 and r.get("seed") == seed), key=lambda r: r["N"])["th"])
        m = G.make("spec_hat" if hat else kind, M, T, th)
        return dict(G.cell(m[0], T, tf, tt), N=m[1])   # exact data
    except Exception as e:
        return dict(E=G.INF, E_d1=G.INF, E_d2=G.INF, N=M, error=repr(e)[:120])


def dense(f, key, tau, levels, N):
    """least N' in (scan level below N, N] with key<=tau on N'..N, step 1 (ill_cond skipped, A-28)."""
    lo = max((L for L in levels if N is not None and L < N), default=None)
    best = N
    for M in (range(N - 1, lo, -1) if lo is not None else ()):
        r = f(M)
        if r[key] <= tau:
            best = M
        elif not r.get("ill_cond"):
            break
    return best


def dn(fit, ts, par, S, key, tau, levels):
    if "per_seed" in S:
        return med([dense(lambda M, s=s: fit(ts, par, M, s), key, tau, levels, N)
                    for s, N in zip(SEEDS, S["per_seed"])])
    return dense(lambda M: fit(ts, par, M, None), key, tau, levels, S["N_tol"])


def role(ts, s, X, k):
    f = ts.split(":")[0]
    if s == "spec":
        return "upper"
    if s == "spec_hat" and f in HATN:
        return "control"                                        # A-29 (a)
    return "hyp" if f in ("f2",) + HATN and X in HYPX and k in HTAU else "A-4"


def classify(idx, fit, levels=G.LEVELS):
    out = []
    for (ts, s), Ss in idx.items():
        for X in ("B", "RBF", "CB3", "CHEB") if s.startswith("spec") else ():
            Sx = idx.get((ts, X))
            for k in (Ss if Sx else ()):
                a, b = Ss[k], Sx[k]
                e = dict(target=ts, spec=s, X=X, metric=k, role=role(ts, s, X, k), N_s=a["N_tol"],
                         N_x=b["N_tol"], outcome=censor(a["N_tol"], b["N_tol"]), excl=None,
                         outcome_strict=censor(a["N_tol_strict"], b["N_tol_strict"]),
                         fu=[a["forced_unreached"], b["forced_unreached"]], ill=[a["ill_cond"], b["ill_cond"]])
                if all(e["fu"]):
                    e["excl"] = "both_fu"
                elif X in CEIL and (e["fu"][1] or b["N_tol"] is None):
                    e["excl"] = "ceiling"                       # A-29 (b); M1-r4: X in CEIL did not reach tau
                elif any(e["ill"]) and e["outcome"] != e["outcome_strict"]:
                    e["excl"] = "ill_cond_rule"                 # m2-r3: both outcomes kept in the record
                Ns, Nx = a["N_tol"], b["N_tol"]
                if e["role"] == "hyp" and not e["excl"] and Ns and Nx and BAND[0] <= Nx / Ns <= BAND[1]:
                    key, tau = k.split("@")[0], float(k.split("@")[1])
                    d = [dn(fit, ts, s, a, key, tau, levels), dn(fit, ts, X, b, key, tau, levels)]
                    e.update(dense=d, outcome_scan=e["outcome"], outcome=censor(*d))
                out.append(e)
    return out


def report(cens):
    h = [e for e in cens if e["role"] == "hyp"]
    c = Counter(e["excl"] or e["outcome"] for e in h)
    return ("H-EC1 cells %d %s | predetermined by ceiling RBF/FOURIER (A-29 b, excluded): %d | dense-n "
            "refined (A-29 d): %d | theta-hat controls ET/EP/TE (A-29 a): %d | ill_cond one side, kept: %d"
            % (len(h), dict(c), c["ceiling"], sum("dense" in e for e in h),
               sum(e["role"] == "control" for e in cens), sum(any(e["ill"]) and not e["excl"] for e in h)))
