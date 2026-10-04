"""EC1 rules after A-29 (plan experiment-plan-EC.md §1, p4 §6), split for size (<=5 KB): noisy branch
*_s01 (ES2 noise sigma*||f||_inf, data seeds 0-4, median N_tol), strict N_tol (ml-16) next to A-28 (a),
forced_unreached incl. no decay, H-EC1 cell status, dense n between scan levels (A-29 (d))."""
import math
from collections import Counter
import numpy as np

SIG, SEEDS = 0.01, (0, 1, 2, 3, 4)
NOISY = {"B_s01": "B", "RBF_s01": "RBF", "spec_hat_s01": "spec_hat"}   # par -> kind (data seeds)
NOISY_T = ("ET:1,5", "EP:2,7", "TE:20", "ET:0.7,4", "EP:1.5,5")      # A-29 (a); last two: probe
HYP_T = ("f2:0.01", "f2:0.001", "ET:0.5,3", "ET:1,5", "EP:2,7", "TE:20")
PROBE_T = ("f2:0.03", "ET:0.7,4", "EP:1.5,5")             # probe: H-EC1-shaped cells, not H-EC1
CEIL, BAND = ("RBF", "FOURIER"), (1.5, 2.5)               # A-29 (b), (d)


def noisy_y(f, tf, seed):
    """ES2 noise on the fit grid: y = f + SIG*||f||_inf*N(0,1), numpy default_rng(seed)."""
    y = f(tf)
    return y + SIG * np.max(np.abs(y)) * np.random.default_rng(seed).standard_normal(y.shape)


def n_tol_strict(recs, key, tau):
    """ml-16 without the A-28 exception: least scan N with key<=tau at it and at all larger scan N."""
    best = None
    for r in sorted((r for r in recs if not r["aux"]), key=lambda r: -r["N"]):
        if not r[key] <= tau:
            break
        best = r["N"]
    return best


def forced(recs, key, tau, C_, p, nmx, aux):
    """Plan §1: C n_max^{-p} > 10 tau (p by n); no decay between aux levels: E(n_2) > 10 tau."""
    if p is not None and p > 0:
        return bool(nmx and C_ * nmx ** (-p) > 10 * tau)
    r2 = next((r for r in recs if r["L"] == aux[1] and r["n"]), None)
    return bool(r2 and r2[key] > 10 * tau)


def med(v):
    """Median over data seeds, unreached = +inf."""
    m = float(np.median([math.inf if x is None else x for x in v]))
    return None if math.isinf(m) else int(m)


def aggregate(prs):
    """Noisy branch summary over data seeds: N_tol median, forced_unreached by majority, ill_cond any."""
    out = {}
    for k in prs[0]["summary"]:
        v = [p["summary"][k] for p in prs]
        N = med([x["N_tol"] for x in v])
        why = Counter(x["unreached"] for x in v if x["unreached"]).most_common(1)
        out[k] = dict(N_tol=N, N_tol_strict=med([x["N_tol_strict"] for x in v]), N_seeds=[x["N_tol"] for x in v],
                      unreached=None if N is not None else (why[0][0] if why else None),
                      ill_cond=any(x["ill_cond"] for x in v), C=None, p=None, forecast=None,
                      forced_unreached=2 * sum(x["forced_unreached"] for x in v) > len(v))
    return out


def rivals(s):
    if s == "spec_hat_s01":
        return "B_s01", "RBF_s01"
    return ("B", "RBF", "CB3", "CHEB") if s.startswith("spec") and s not in NOISY else ()


def status(ts, s, X, k, Ss, Sx, censor):
    """H-EC1 cell status (A-29 (a), (b); m2-r3) with outcomes by A-28 and by strict N_tol side by side."""
    key, tau = k.split("@")[0], float(k.split("@")[1])
    noisy = s in NOISY
    hyp = (ts in HYP_T + PROBE_T and key == "E" and NOISY.get(X, X) in ("B", "RBF")
           and tau in ((1e-2, 1e-4, 1e-6) if noisy else (1e-4, 1e-6))
           and (s in ("spec+0.05", "spec-0.05") or noisy or (s == "spec_hat" and ts.startswith("f2"))))
    o, o_s = censor(Ss["N_tol"], Sx["N_tol"]), censor(Ss["N_tol_strict"], Sx["N_tol_strict"])
    fs, fx, ic = Ss["forced_unreached"], Sx["forced_unreached"], Ss["ill_cond"] or Sx["ill_cond"]
    st = ("control" if s == "spec" or (s == "spec_hat" and not ts.startswith("f2")) else
          "outside_H" if not hyp else "excluded_FU_both" if fs and fx else
          "ceiling" if fx and NOISY.get(X, X) in CEIL else
          "excluded_ill_cond" if ic and o != o_s else "in")
    return dict(N_s=Ss["N_tol"], N_x=Sx["N_tol"], N_s_strict=Ss["N_tol_strict"], N_x_strict=Sx["N_tol_strict"],
                outcome=o, outcome_strict=o_s, status=st, fu_s=fs, fu_x=fx, ic_s=Ss["ill_cond"], ic_x=Sx["ill_cond"])


def boundary(Ns, Nx):
    return Ns is not None and Nx is not None and BAND[0] <= Nx / Ns <= BAND[1]


def dense_tol(drecs, key, tau, N):
    """A-29 (d): least dense N below the scan N_tol with key<=tau down from N_tol (ill_cond skipped)."""
    best = N
    for r in sorted(drecs, key=lambda r: -r["N"]):
        if r["N"] >= N:
            continue
        if r[key] <= tau:
            best = r["N"]
        elif not r.get("ill_cond"):
            break
    return best


def dense(c, dz, levels, censor):
    """Boundary cell c: per side (per data seed) N in (lower scan level, N_tol), step 1; median over seeds."""
    key, tau = c["metric"].split("@")[0], float(c["metric"].split("@")[1])
    res = []
    for side in (c["spec"], c["X"]):
        v = []
        for pr, dn in dz[(c["target"], side)]:
            N = pr["summary"][c["metric"]]["N_tol"]
            lo = max([L for L in levels if N is not None and L < N], default=None)
            v.append(N if lo is None else dense_tol(dn(list(range(lo + 1, N))), key, tau, N))
        res.append(med(v))
    return dict(N_s_dense=res[0], N_x_dense=res[1], outcome_dense=censor(*res))


def tally(cens):
    """H-EC1 summary: counts by (status, outcome); ceiling cells as a separate row (A-29 (b))."""
    h = [c for c in cens if c["status"] not in ("control", "outside_H")]
    cnt = Counter("%s:%s" % (c["status"], c.get("outcome_dense", c["outcome"])) for c in h)
    row = lambda c: [c["target"], c["spec"], c["X"], c["metric"], c["outcome"], c["outcome_strict"]]
    return dict(counts=dict(sorted(cnt.items())), ceiling=[row(c) for c in h if c["status"] == "ceiling"],
                ill_cond_one_side=[row(c) for c in h if c["status"] == "in" and (c["ic_s"] or c["ic_x"])])
