"""EC1 pair run and pair summary (former run_ec1.run_pair / summarize, ec1_util n_tol / ill_flag / rate /
forecast, ec1_rules n_tol_strict / forced, ec1_dense noisy / seed_median). Numerics verbatim."""
from __future__ import annotations

import math
import time

import numpy as np

from minimal_kan.basis import grid as grids

from . import _base as E
from . import _cell as G

SIG, SEEDS = 0.01, (1, 2, 3, 4, 5)              # A-29 (a): noise SIG*||f||_inf*N(0,1), data seeds


def noisy(y, seed):
    return y + SIG * np.abs(y).max() * np.random.default_rng(seed).standard_normal(len(y))


def run_pair(T, kind, dl, tf, tt, y, levels, ys=None):   # ys: noisy data of the theta search (A-29 (a))
    recs, hat = [], None
    if ys is not None:                 # A-30: one theta-hat search per data seed on the coarse grid n=4 (as ES2)
        x = grids.uniform(4, T["a"], T["b"])
        try:
            th, v, nev = E.search(lambda z: G.resid(T["mk"](z, x), tf, ys), T["fam"])
            hat = (th, dict(search_val=v, n_eval=nev, search_n=4))
        except Exception as e:         # recorded on every level below, not dropped
            hat = e
    for L in levels:
        t0, th, ex = time.time(), T["th"] * (1 + dl), {}
        try:
            if kind == "spec_hat":     # A-21 on the same (noisy) fit data; N_par = n + 2 + dim theta
                n = L - 2 - len(T["th"])
                if n < 3:
                    continue
                if isinstance(hat, Exception):
                    raise hat
                if hat is not None:    # A-30: theta-hat of this data seed on all levels; fit on exact y
                    th, ex = hat[0], dict(hat[1])
                else:
                    x = grids.uniform(n, T["a"], T["b"])
                    th, v, nev = E.search(lambda z: G.resid(T["mk"](z, x), tf, y if ys is None else ys), T["fam"])
                    ex = dict(search_val=v, n_eval=nev)
            m = G.make(kind, L, T, th)
            if m is None:
                continue
            r = dict(G.cell(m[0], T, tf, tt), N=m[1], n=m[2])
        except Exception as e:         # recorded, not dropped
            r = dict(E=G.INF, E_d1=G.INF, E_d2=G.INF, error=repr(e)[:200], N=L, n=None)
        recs.append(dict(r, L=L, aux=L not in G.LEVELS, th=np.asarray(th, float).tolist(),
                         t=time.time() - t0, **ex))
    return recs


def pair_records(ts, par, seeds=SEEDS):
    """All level records of one (target, parametrization) pair, as the former load() computed them."""
    T = G.target(ts)
    tf, tt = grids_for(T)
    kind, dl = G.KIND[par], G.DLT.get(par, 0.)
    y, lv = T["f"](tf), sorted(set(G.LEVELS) | set(G.AUX))
    if kind != "spec_hat_n":
        return run_pair(T, kind, dl, tf, tt, y, lv)
    return [dict(r, seed=s) for s in seeds for r in run_pair(T, "spec_hat", dl, tf, tt, y, lv, noisy(y, s))]


def grids_for(T):
    return G.grids_for(T)


def n_tol(recs, key, tau):
    """ml-16 + A-28 (a): least scan N with key<=tau, such that key<=tau at all larger scan N except
    levels flagged ill_cond; else (None, reason)."""
    sc, best = [r for r in recs if not r["aux"]], None
    for r in sorted(sc, key=lambda r: -r["N"]):
        if r[key] <= tau:
            best = r["N"]
        elif not r.get("ill_cond"):
            break
    if best is not None:
        return best, None
    bad = [r for r in sc if not r[key] <= tau]
    return None, ("ill_cond" if any(r.get("ill_cond") for r in bad) else "expressivity")


def n_tol_strict(recs, key, tau):
    """ml-16 without the A-28 exception: least scan N with key<=tau at it and at all larger scan N."""
    best = None
    for r in sorted((r for r in recs if not r["aux"]), key=lambda r: -r["N"]):
        if not r[key] <= tau:
            break
        best = r["N"]
    return best


def ill_flag(recs, key, tau, N, why):
    if N is None:
        return why == "ill_cond"
    return any(r["N"] > N and not r[key] <= tau and bool(r.get("ill_cond")) for r in recs if not r["aux"])


def rate(recs, key, aux=G.AUX):
    """E ~ C n^{-p} from levels aux; (None, None) if unusable."""
    r = {x["L"]: x for x in recs}
    if any(L not in r or r[L]["n"] is None for L in aux):
        return None, None
    r1, r2 = r[aux[0]], r[aux[1]]
    if not (1e-13 < r2[key] < r1[key]):
        return None, None
    p = math.log(r1[key] / r2[key]) / math.log(r2["n"] / r1["n"])
    return r2[key] * r2["n"] ** p, p


def forecast(C_, p, tau, off):
    """p4 §6: N = n + off, n = ceil((C/tau)^{1/p})."""
    return None if p is None or p <= 0 or off is None else math.ceil((C_ / tau) ** (1 / p)) + off


def forced(recs, key, tau, C_, p, nmx, aux=G.AUX):
    """Plan §1: C n_max^{-p} > 10 tau (p by n); no decay between aux levels: E(n_2) > 10 tau."""
    if p is not None and p > 0:
        return bool(nmx and C_ * nmx ** (-p) > 10 * tau)
    r2 = next((r for r in recs if r["L"] == aux[1] and r["n"]), None)
    return bool(r2 and r2[key] > 10 * tau)


def med(v):
    """median over data seeds, unreached = +inf (lower middle for even count)."""
    v = sorted(G.INF if x is None else x for x in v)
    m = v[(len(v) - 1) // 2]
    return None if m == G.INF else m


def seed_median(ss):
    h, out = len(ss) // 2 + 1, {}
    for k in ss[0]:
        N = med([s[k]["N_tol"] for s in ss])
        out[k] = dict(N_tol=N, N_tol_strict=med([s[k]["N_tol_strict"] for s in ss]),
                      unreached=None if N else "median", ill_cond=sum(s[k]["ill_cond"] for s in ss) >= h,
                      C=None, p=None, forecast=None, per_seed=[s[k]["N_tol"] for s in ss],
                      forced_unreached=sum(s[k]["forced_unreached"] for s in ss) >= h)
    return out


def summarize(recs, kind, T):
    if kind == "spec_hat_n":                     # A-29 (a): median over data seeds
        return seed_median([summarize([r for r in recs if r.get("seed") == s], "spec_hat", T) for s in SEEDS])
    off = 2 + len(T["th"]) if kind == "spec_hat" else G.OFF.get(kind)
    nmx, out = next((r["n"] for r in recs if r["L"] == G.NMAX and r["n"]), None), {}
    for key, taus in G.TAU.items():
        Cc, p = rate(recs, key)
        for tau in taus:
            N, why = n_tol(recs, key, tau)
            out["%s@%g" % (key, tau)] = dict(
                N_tol=N, N_tol_strict=n_tol_strict(recs, key, tau), unreached=why,
                ill_cond=ill_flag(recs, key, tau, N, why), C=Cc, p=p, forecast=forecast(Cc, p, tau, off),
                forced_unreached=forced(recs, key, tau, Cc, p, nmx))
    return out
