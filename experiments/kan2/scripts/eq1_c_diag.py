"""EQ1-c diagnostics (plan 11, A-19): old c_R formula vs pinv limit; GD dist vs step."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import run_eq1 as R  # noqa
from eq_common import ROOT, VARS, DT  # noqa

L, bad = [], []
for gen in R.GN:
    for n in (5, 10, 20):
        for f in R.TG:
            cl, V = R.group(gen, n, .5, 0., f)
            for var in VARS[:4]:
                Lam = V[var][0]
                Gv = cl.B @ Lam
                ref = Lam @ (torch.linalg.pinv(Gv, rtol=1e-5) @ cl.y)
                P = Lam @ Lam.T
                S = cl.B @ P @ cl.B.T
                old = P @ cl.B.T @ torch.linalg.solve(S, cl.y)
                d = cl.dist(old, ref)
                bad.append((d, f"{gen} n={n} {f} {var} K={cl.K} N={cl.B.shape[1]} rankG={cl.rank} "
                               f"old-vs-pinv={d:.1e} cond(BQB^T)={torch.linalg.cond(S).item():.1e}"))
L.append(f"old c_R vs Lam pinv(B Lam) y: {sum(d > 1e-8 for d, _ in bad)}/{len(bad)} > 1e-8; top 6:")
L += [s for d, s in sorted(bad, key=lambda x: x[0])[-6:]]
for gen, n, f, var in (("B", 5, "f2", "theta"), ("B", 10, "f2", "theta"),
                       ("B", 20, "f2", "interp"), ("T2", 20, "f3", "theta")):
    cl, V = R.group(gen, n, .5, 0., f)
    Lam, A, Lp, H, g, lm, lmin = V[var]
    ref = Lam @ (torch.linalg.pinv(cl.B @ Lam, rtol=1e-5) @ cl.y)
    v, eta, tr = torch.zeros(H.shape[0], dtype=DT), .9 * 2 / lm, []
    for k in range(20001):
        if k in (0, 100, 1000, 5000, 20000):
            tr.append(f"{k}:{cl.dist(Lam @ v, ref):.1e}")
        v = v - eta * (H @ v - g)
    L.append(f"GD-own {gen} n={n} {f} {var} K={cl.K} rankG={cl.rank} lmin+/lmax={lmin / lm:.1e} "
             "dist_ref@step " + " ".join(tr) + f" |grad|={(H @ v - g).norm().item():.1e}")
(_P.RAW / "EQ1-c-diag.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
