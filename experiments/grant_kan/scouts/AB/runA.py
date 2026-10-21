"""Scout A — extrapolation. Usage: OMP_NUM_THREADS=1 PYTHONPATH=src python runA.py <target>"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import abcore as C

A, B, SPLIT = -1.0, 0.6, 0.3
PS = [9, 13, 17, 25, 33, 49]
METHODS = ["ms", "ms_fine", "ms_B", "bspl3", "cheb", "fourier_ext", "fourier_per", "rbf"]
T_IN = np.linspace(A, B, 1601); T_NEAR = np.linspace(B, 1.0, 401)[1:]; T_FAR = np.linspace(1.0, 1.4, 401)[1:]

def fine(K, x, y, sh):
    key = {"T": "gamma", "ET": "gamma", "H": "p", "EP": "l1"}.get(sh["family"])
    if key is None:
        return None
    mfit = x <= SPLIT; best = None
    for m in np.linspace(0.8, 1.25, 31):
        s2 = {**sh, key: sh[key] * m}
        if not C.ms_ok(s2, K, A, SPLIT) or not C.ms_ok(s2, K, A, B):
            continue
        try:
            f = C.Fitted("ms", s2, K, A, SPLIT, x[mfit], y[mfit]); e = C.rmse(f(x[~mfit]) - y[~mfit])
        except Exception:
            continue
        if best is None or e < best[0]:
            best = (e, s2)
    return best

def run(name, sigma=0.0):
    out = []
    for seed in (1, 2, 3):
        rng = np.random.default_rng(1000 + seed)
        x = np.sort(rng.uniform(A, B, 2000)); y = C.tgt(name, x) + sigma * np.random.default_rng(77 + seed).standard_normal(x.size)
        for P in PS:
            sel_ms = None
            for meth in METHODS:
                t0 = time.time()
                if meth == "ms_fine":
                    if sel_ms is None:
                        continue
                    fb = fine(P, x, y, sel_ms)
                    if fb is None:
                        continue
                    f = C.Fitted("ms", fb[1], P, A, B, x, y); sh, n, fwd = fb[1], 31, fb[0]
                else:
                    kind = "ms" if meth == "ms" else meth
                    if meth == "bspl3" and P < 5:
                        continue
                    r = C.fit_select_fwd(kind, P if not (meth.startswith("fourier") and P % 2 == 0) else P - 1, A, B, x, y, SPLIT, None)
                    if r is None:
                        out.append(dict(target=name, seed=seed, P=P, method=meth, status="none")); continue
                    f, sh, n, fwd = r
                    if meth == "ms":
                        sel_ms = sh
                rec = dict(target=name, seed=seed, P=P, method=meth, shape=sh, n_cand=n, fwd=fwd,
                           e_in=C.rmse(f(T_IN) - C.tgt(name, T_IN)),
                           e_near=C.rmse(f(T_NEAR) - C.tgt(name, T_NEAR)),
                           e_far=C.rmse(f(T_FAR) - C.tgt(name, T_FAR)),
                           cont_res=getattr(f, "cont_res", None), sec=round(time.time() - t0, 3))
                out.append(rec)
    os.makedirs(os.path.join(HERE, "raw"), exist_ok=True)
    tag = f"A_{name}" + (f"_s{sigma:g}" if sigma else "")
    with open(os.path.join(HERE, "raw", tag + ".json"), "w") as fh:
        json.dump(dict(target=name, sigma=sigma, W1=C.W1, W2=C.W2, records=out), fh)
    print("DONE", name, len(out))

if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
