"""Scout B — sample efficiency and noise. Usage: python runB.py <target>  (A1,A3,A4,A5,B7,B8)"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import abcore as C
from grant_bench import edges12 as E

A, B = -1.0, 1.0
NS = [50, 100, 200, 400, 800]; SIGMAS = [0.0, 0.01, 0.05]
PS = [5, 7, 9, 13, 17, 25, 33, 49, 65]
METHODS = ["ms", "ms_B", "bspl3", "cheb", "fourier_ext", "fourier_per", "rbf"]

def cands(meth, K):
    if meth == "ms":
        return "ms", [s for s in C.ms_stage1(B - A) if C.ms_ok(s, K, A, B)]
    return C.base_cands(meth, B - A)

def Kfix(meth, K):
    kind = "ms" if meth in ("ms", "ms_B") else C.base_cands(meth, 2.0)[0]
    if kind == "fourier" and K % 2 == 0: return K - 1
    if kind == "ms" and K < 5: return None
    return K

def feats(kind, sh, K, x):
    return E.features(E.spec(kind, K, a=A, b=B, **sh), x)

def design(specs, X):
    """Additive design: concat per-coordinate features (each centred; one global intercept)."""
    return np.hstack([feats(k, sh, K, X[:, i]) for i, (k, sh, K) in enumerate(specs)])

def val_err(specs, Xf, yf, Xv, yv):
    try:
        m = C.lsq(design(specs, Xf), yf)
        return C.rmse(C.predict(design(specs, Xv), m) - yv)
    except Exception:
        return np.inf

def select(meth, X, y, rng):
    d = X.shape[1]; n = len(y); idx = rng.permutation(n); nf = int(0.75 * n)
    f, v = idx[:nf], idx[nf:]
    best = None
    for P in PS:
        K = Kfix(meth, P)
        if K is None or K * d > 0.75 * nf:
            continue
        kind, cl = cands(meth, K)
        if not cl: continue
        specs = [(kind, cl[0], K)] * d
        for i in range(d):                       # coordinate-wise selection, same for all methods
            bi = None
            for sh in cl:
                if meth == "ms":
                    trial = list(specs); trial[i] = (kind, sh, K)
                    e = val_err(trial, X[f], y[f], X[v], y[v])
                    if bi is None or e < bi[0]: bi = (e, sh)
                else:
                    trial = list(specs); trial[i] = (kind, sh, K)
                    e = val_err(trial, X[f], y[f], X[v], y[v])
                    if bi is None or e < bi[0]: bi = (e, sh)
            sh1 = bi[1]
            if meth == "ms":                      # stage 2 around the stage-1 choice
                for sh2 in C.ms_stage2(sh1):
                    if not C.ms_ok(sh2, K, A, B): continue
                    trial = list(specs); trial[i] = (kind, sh2, K)
                    e = val_err(trial, X[f], y[f], X[v], y[v])
                    if e < bi[0]: bi = (e, sh2)
            specs[i] = (kind, bi[1], K)
        e = val_err(specs, X[f], y[f], X[v], y[v])
        if np.isfinite(e) and (best is None or e < best[0]):
            best = (e, P, list(specs))
    return best

def run(name):
    d = 2 if name.startswith("B") else 1
    f = (lambda X: C.tgt2(name, X)) if d == 2 else (lambda X: C.tgt(name, X[:, 0]))
    rte = np.random.default_rng(7); Xte = rte.uniform(A, B, (5000, d)); yte = f(Xte)
    out = []
    for seed in (1, 2, 3):
        for N in NS:
            rng = np.random.default_rng(100 * seed + N)
            X = rng.uniform(A, B, (N, d)); clean = f(X)
            for sg in SIGMAS:
                y = clean + sg * np.random.default_rng(seed * 7919 + N).standard_normal(N)
                for meth in METHODS:
                    t0 = time.time()
                    r = select(meth, X, y, np.random.default_rng(seed))
                    if r is None:
                        out.append(dict(target=name, seed=seed, N=N, sigma=sg, method=meth, status="none")); continue
                    e, P, specs = r
                    m = C.lsq(design(specs, X), y)
                    et = C.rmse(C.predict(design(specs, Xte), m) - yte)
                    out.append(dict(target=name, seed=seed, N=N, sigma=sg, method=meth, P=P,
                                    shapes=[s[1] for s in specs], val=e, test=et, sec=round(time.time() - t0, 2)))
    with open(os.path.join(HERE, "raw", f"B_{name}.json"), "w") as fh:
        json.dump(dict(target=name, records=out), fh)
    print("DONE", name, len(out))

if __name__ == "__main__":
    run(sys.argv[1])
