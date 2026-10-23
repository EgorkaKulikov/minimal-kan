"""Scout-2 diagnostic (not a method): ms edge with the EXACT oscillation frequency (oracle) on the
scout-2 targets. Upper bound of what an accurate shape selection could give; separates the
selection-resolution effect (lattice >= 5 % away by design) from the approximation mechanism."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scout2_run as S
from minimal_kan.bench.grant_bench import edges12 as E

names = sys.argv[1:]
out = {}
for nm in names:
    cfg = S.targets()[nm]
    xs = np.linspace(-1, 1, 200001); scale = float(np.max(np.abs(S.raw_f(cfg, xs))))
    g = lambda s, n: np.random.default_rng(s).uniform(-1, 1, size=n)
    xtr, xte = g(1, S.N_TR), g(3, S.N_TE)
    ytr, yte = S.raw_f(cfg, xtr) / scale, S.raw_f(cfg, xte) / scale
    sh = {"family": "T", "gamma": cfg["omega"]} if cfg["mu"] == 0 else {"family": "ET", "mu": cfg["mu"], "gamma": cfg["omega"]}
    rows = []
    for P in S.PS:
        K = P
        if not S.admissible_ms(sh, K):
            rows.append((P, None)); continue
        s = E.spec("ms", K, **sh)
        coef, c, ym = S.lsq(E.features(s, xtr), ytr)
        rows.append((P, S.rmse(E.features(s, xte), coef, c, ym, yte)))
    out[nm] = dict(shape=sh, rows=rows)
    print(nm, sh, " ".join(f"{p}:{'-' if e is None else f'{e:.1e}'}" for p, e in rows), flush=True)
json.dump(out, open(os.path.join(S.OUT, "oracle.json"), "w"), indent=1)
