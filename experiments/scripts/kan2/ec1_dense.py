"""EC1 v4 (plan experiment-plan-EC.md §1, A-29): noisy theta-hat branch (sigma=0.01, data seeds, as ES2),
strict N_tol (EC4 column), forced_unreached incl. p<=0, labels of H-EC1 cells, dense-n refinement."""
import math
from collections import Counter
import numpy as np
SIG, SEEDS = 0.01, (1, 2, 3, 4, 5)              # A-29 (a): noise SIG*||f||_inf*N(0,1), data seeds
HATN = ("ET", "EP", "TE")                       # family targets: noiseless theta-hat = control
CEIL, HYPX = ("RBF", "FOURIER"), ("B", "RBF")   # A-29 (b): class ceiling; H-EC1 competitors
BAND, HTAU = (1.5, 2.5), ("E@0.0001", "E@1e-06")
INF = math.inf


def keyx(kind):
    return [SIG, list(SEEDS)] if kind == "spec_hat_n" else []


def noisy(y, seed):
    return y + SIG * np.abs(y).max() * np.random.default_rng(seed).standard_normal(len(y))


def med(v):
    """median over data seeds, unreached = +inf (lower middle for even count)."""
    v = sorted(INF if x is None else x for x in v)
    m = v[(len(v) - 1) // 2]
    return None if m == INF else m


def n_strict(recs, key, tau):
    """ml-16 strict: least scan N with key<=tau there and at all larger scan N (no A-28 exception)."""
    best = None
    for r in sorted((r for r in recs if not r["aux"]), key=lambda r: -r["N"]):
        if not r[key] <= tau:
            break
        best = r["N"]
    return best


def fu(recs, key, tau, C, p, nmx, aux2):
    """forced_unreached (plan §1, rate by n): C nmax^-p > 10 tau; p<=0 or unusable rate: E(N2) > 10 tau."""
    if p and p > 0 and nmx:
        return bool(C * nmx ** (-p) > 10 * tau)
    r2 = next((r for r in recs if r["L"] == aux2 and r["n"]), None)
    return bool(r2 is not None and r2[key] > 10 * tau)


def seed_median(ss):
    h, out = len(ss) // 2 + 1, {}
    for k in ss[0]:
        N = med([s[k]["N_tol"] for s in ss])
        out[k] = dict(N_tol=N, N_tol_strict=med([s[k]["N_tol_strict"] for s in ss]),
                      unreached=None if N else "median", ill_cond=sum(s[k]["ill_cond"] for s in ss) >= h,
                      C=None, p=None, forecast=None, per_seed=[s[k]["N_tol"] for s in ss],
                      forced_unreached=sum(s[k]["forced_unreached"] for s in ss) >= h)
    return out


def fitter(ctx, G):
    """record at N=M (A-29 (d)); theta-hat: value of the nearest scan level above M (no new search)."""
    def fit(ts, par, M, seed):
        T, tf, tt, kind, dl, pr, _ = ctx[(ts, par)]
        dc, dk = pr.setdefault("dense_n", {}), "%d:%s" % (M, seed)
        if dk not in dc:
            hat, th = kind.startswith("spec_hat"), T["th"] * (1 + dl)
            try:
                if hat:
                    th = np.asarray(min((r for r in pr["records"] if r["N"] >= M and r["n"] and not r["aux"]
                                         and r.get("seed") == seed), key=lambda r: r["N"])["th"])
                m = G.make("spec_hat" if hat else kind, M, T, th)
                dc[dk] = dict(G.cell(m[0], T, tf, tt), N=m[1])   # exact data
            except Exception as e:
                dc[dk] = dict(E=INF, E_d1=INF, E_d2=INF, N=M, error=repr(e)[:120])
            pr["_dirty"] = 1
        return dc[dk]
    return fit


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


def classify(idx, fit, levels, censor):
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
