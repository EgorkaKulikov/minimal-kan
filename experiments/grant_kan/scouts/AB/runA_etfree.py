"""Declared sensitivity ms_ETfree (rule file): ET lattice without gamma*(b-a)<pi; only |lambda|h<=2 and validity.
Also ms_ETfree_fine: + golden search of gamma and mu multipliers (31x5)."""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import abcore as C
from grant_bench import edges12 as E
A, B, SPLIT = -1.0, 0.6, 0.3
T_IN = np.linspace(A, B, 1601); T_NEAR = np.linspace(B, 1.0, 401)[1:]; T_FAR = np.linspace(1.0, 1.4, 401)[1:]
def ok(sh, K, a, b):
    if C.lam_abs(sh) * (b - a) / (K - 2) > 2.0: return False
    try: return E.ms_valid(E.spec("ms", K, a=a, b=b, **sh))
    except Exception: return False
def stage1():
    c = [{"family": "B"}] + [{"family": "T", "gamma": g} for g in C.GAMMA_GRID] + [{"family": "H", "p": p} for p in C.H_PS]
    c += [{"family": "EP", "l1": a, "l2": b} for a, b in C.EP_PAIRS]
    c += [{"family": "ET", "mu": m, "gamma": g} for m in C.ET_MUS for g in C.GAMMA_GRID]
    return c
def score(cands, K, x, y):
    m = x <= SPLIT; best = None
    for sh in cands:
        if not ok(sh, K, A, SPLIT) or not ok(sh, K, A, B): continue
        try:
            f = C.Fitted("ms", sh, K, A, SPLIT, x[m], y[m]); e = C.rmse(f(x[~m]) - y[~m])
        except Exception: continue
        if np.isfinite(e) and (best is None or e < best[0]): best = (e, sh)
    return best
out = []
for name in ("A1", "A3", "A2", "A5"):
    for sigma in (0.0, 0.01):
        for seed in (1, 2, 3):
            rng = np.random.default_rng(1000 + seed); x = np.sort(rng.uniform(A, B, 2000)); y = C.tgt(name, x)
            if sigma: y = y + sigma * np.random.default_rng(77 + seed).standard_normal(x.size)
            for P in (13, 17, 25, 33, 49):
                b1 = score(stage1(), P, x, y)
                if b1 is None: continue
                b2 = score(C.ms_stage2(b1[1]), P, x, y) or b1
                sh = b2[1]; fine = [sh]
                if sh["family"] in ("T", "ET"):
                    for mg in np.linspace(0.8, 1.25, 31):
                        if sh["family"] == "T": fine.append({**sh, "gamma": sh["gamma"] * mg})
                        else: fine += [{**sh, "gamma": sh["gamma"] * mg, "mu": sh["mu"] * mm} for mm in (0.5, 0.75, 1.0, 1.33, 2.0)]
                b3 = score(fine, P, x, y) or b2
                for meth, bb in (("ms_ETfree", b2), ("ms_ETfree_fine", b3)):
                    f = C.Fitted("ms", bb[1], P, A, B, x, y)
                    out.append(dict(target=name, sigma=sigma, seed=seed, P=P, method=meth, shape=bb[1], fwd=bb[0],
                                    e_in=C.rmse(f(T_IN) - C.tgt(name, T_IN)), e_near=C.rmse(f(T_NEAR) - C.tgt(name, T_NEAR)),
                                    e_far=C.rmse(f(T_FAR) - C.tgt(name, T_FAR))))
json.dump(out, open(os.path.join(HERE, "raw", "A_etfree.json"), "w")); print("DONE etfree", len(out))
