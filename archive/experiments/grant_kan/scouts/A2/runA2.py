"""Scout A2 runner. Usage: OMP_NUM_THREADS=1 PYTHONPATH=src python runA2.py S1 [S2 ...]"""
import json, os, sys, time
import numpy as np
import torch
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a2core as C

SIGMAS = (0.01, 0.05, 0.1)
HS = (0.1, 0.25, 0.5)
SEEDS = (1, 2, 3, 4, 5)
_okc = {}


def ok(sh, K, a, b, ect):
    key = (tuple(sorted(sh.items())), K, round(a, 9), round(b, 9), ect)
    if key not in _okc:
        _okc[key] = C.ms_ok(sh, K, a, b, ect)
    return _okc[key]


def stage1():
    c = [{"family": "B"}] + [{"family": "T", "gamma": g} for g in C.GAMMA_GRID]
    c += [{"family": "H", "p": p} for p in C.H_PS]
    c += [{"family": "EP", "l1": a, "l2": b} for a, b in C.EP_PAIRS]
    c += [{"family": "ET", "mu": m, "gamma": g} for m in C.ET_MUS for g in C.GAMMA_GRID]
    return c


def stage2(sh):
    f = sh["family"]; out = [sh]
    if f == "T": out += [{**sh, "gamma": sh["gamma"] * m} for m in C.FINE]
    elif f == "H": out += [{**sh, "p": sh["p"] * m} for m in C.FINE]
    elif f == "EP": out += [{**sh, "l1": sh["l1"] * m} for m in C.FINE] + [{**sh, "l2": sh["l2"] * m} for m in C.FINE]
    elif f == "ET": out += [{**sh, "gamma": sh["gamma"] * m, "mu": sh["mu"] * mm} for m in C.FINE for mm in C.MU_FINE]
    return out


def sel_generic(kind, cfgs, x, y, Tv, xv, yv, ect=None):
    """Forward validation over (P, shape); returns best (err, K, shape)."""
    best = None
    mf = x <= Tv + 1e-12
    for K, sh in cfgs:
        if kind == "ms" and not (ok(sh, K, 0.0, Tv, ect) and ok(sh, K, 0.0, C.T, ect)):
            continue
        try:
            f = C.Fit(kind, sh, K, 0.0, Tv, x[mf], y[mf]); e = C.rmse(f(xv) - yv)
        except Exception:
            continue
        if np.isfinite(e) and (best is None or e < best[0]):
            best = (e, K, sh)
    return best


def ms_select(x, y, Tv, xv, yv, ect):
    best = None; n = 0
    for K in C.PS:
        b1 = sel_generic("ms", [(K, s) for s in stage1()], x, y, Tv, xv, yv, ect)
        if b1 is None:
            continue
        b2 = sel_generic("ms", [(K, s) for s in stage2(b1[2])], x, y, Tv, xv, yv, ect) or b1
        if best is None or b2[0] < best[0]:
            best = b2
    return best


def ar_fit(y, p):
    Y = y[p:]; X = np.column_stack([np.ones(len(Y))] + [y[p - i:len(y) - i] for i in range(1, p + 1)])
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def ar_fc(y, p, coef, h):
    hist = list(y[-p:]); out = []
    for _ in range(h):
        v = coef[0] + sum(coef[i] * hist[-i] for i in range(1, p + 1)); out.append(v); hist.append(v)
    return np.array(out)


def snaive_fc(y, L, h):
    hist = list(y); out = []
    for _ in range(h):
        v = hist[-L]; out.append(v); hist.append(v)
    return np.array(out)


def run(name):
    recs = []
    dt = C.T / (C.N - 1)
    x = np.linspace(0.0, C.T, C.N)
    for sigma in SIGMAS:
        for H in HS:
            nh = int(round(H / dt)); xh = C.T + dt * np.arange(1, nh + 1)
            nv = nh; Tv = x[C.N - 1 - nv]; xv = x[C.N - nv:]
            for seed in SEEDS:
                rng = np.random.default_rng(10_000 + seed)
                ph = rng.uniform(0, 2 * np.pi, 2)
                y = C.signal(name, x, ph) + sigma * np.random.default_rng(20_000 + seed).standard_normal(C.N)
                yv = y[C.N - nv:]; truth = C.signal(name, xh, ph)
                def rec(method, fc, extra):
                    recs.append(dict(series=name, sigma=sigma, H=H, seed=seed, method=method,
                                     err=C.rmse(fc - truth) if fc is not None else None, **extra))
                t0 = time.time()
                for meth, ect in (("ms_free", False), ("ms_ECT", True)):
                    b = ms_select(x, y, Tv, xv, yv, ect)
                    if b is None:
                        rec(meth, None, {"status": "none"}); continue
                    f = C.Fit("ms", b[2], b[1], 0.0, C.T, x, y)
                    rec(meth, f(xh), {"K": b[1], "shape": b[2], "val": b[0]})
                pers = C.T * np.geomspace(0.3, 2.5, 230)
                cf = [(K, {"period": float(p)}) for K in C.PS for p in pers]
                b = sel_generic("fourier", cf, x, y, Tv, xv, yv)
                f = C.Fit("fourier", b[2], b[1], 0.0, C.T, x, y); rec("fourier_fine", f(xh), {"K": b[1], "shape": b[2]})
                for meth, kind, cfgs in (("cheb", "cheb", [(K, {}) for K in C.PS]),
                                         ("bspl3", "bspl", [(K, {"k": 3}) for K in C.PS]),
                                         ("bspl2", "bspl", [(K, {"k": 2}) for K in C.PS]),
                                         ("rbf", "rbf", [(K, {"width_ratio": w}) for K in C.PS for w in (0.5, 1.0, 2.0)])):
                    b = sel_generic(kind, cfgs, x, y, Tv, xv, yv)
                    if b is None:
                        rec(meth, None, {"status": "none"}); continue
                    f = C.Fit(kind, b[2], b[1], 0.0, C.T, x, y); rec(meth, f(xh), {"K": b[1], "shape": b[2]})
                ytr = y[:C.N - nv]; best = None
                for p in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
                    if p * 3 >= len(ytr): continue
                    e = C.rmse(ar_fc(ytr, p, ar_fit(ytr, p), nv) - yv)
                    if np.isfinite(e) and (best is None or e < best[0]): best = (e, p)
                p = best[1]; rec("ar", ar_fc(y, p, ar_fit(y, p), nh), {"p": p})
                best = None
                for L in range(2, int(0.66 * len(ytr))):
                    e = C.rmse(snaive_fc(ytr, L, nv) - yv)
                    if best is None or e < best[0]: best = (e, L)
                rec("snaive", snaive_fc(y, best[1], nh), {"L": best[1]})
                print(name, sigma, H, seed, round(time.time() - t0, 1), flush=True)
    json.dump(dict(series=name, omega=C.OM, records=recs), open(os.path.join(HERE, "raw", f"A2_{name}.json"), "w"))
    print("DONE", name, len(recs), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
