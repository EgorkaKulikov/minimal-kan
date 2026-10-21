import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import abcore as C
A, B, SPLIT = -1.0, 0.6, 0.3
T_IN = np.linspace(A, B, 1601); T_NEAR = np.linspace(B, 1.0, 401)[1:]; T_FAR = np.linspace(1.0, 1.4, 401)[1:]
out = []
for name in ("A1", "A2", "A3", "A5"):
    for sigma in (0.0, 0.01):
        for seed in (1, 2, 3):
            rng = np.random.default_rng(1000 + seed)
            x = np.sort(rng.uniform(A, B, 2000)); y = C.tgt(name, x)
            if sigma: y = y + sigma * np.random.default_rng(77 + seed).standard_normal(x.size)
            m = x <= SPLIT
            for P in (9, 13, 17, 25, 33, 49):
                K = P if P % 2 else P - 1
                best = None
                for per in (B - A) * np.linspace(0.5, 2.5, 81):
                    f = C.Fitted("fourier", {"period": float(per)}, K, A, SPLIT, x[m], y[m])
                    e = C.rmse(f(x[~m]) - y[~m])
                    if best is None or e < best[0]: best = (e, float(per))
                f = C.Fitted("fourier", {"period": best[1]}, K, A, B, x, y)
                out.append(dict(target=name, sigma=sigma, seed=seed, P=P, method="fourier_fine", period=best[1], fwd=best[0],
                                e_in=C.rmse(f(T_IN) - C.tgt(name, T_IN)), e_near=C.rmse(f(T_NEAR) - C.tgt(name, T_NEAR)),
                                e_far=C.rmse(f(T_FAR) - C.tgt(name, T_FAR))))
json.dump(out, open(os.path.join(HERE, "raw", "A_fourier_fine.json"), "w"))
print("DONE ffine", len(out))
