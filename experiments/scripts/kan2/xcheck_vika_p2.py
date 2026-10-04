# -*- coding: utf-8 -*-
"""A-37 xcheck, part B: new-vika-type Cauchy problem on our residual-only criterion.
z' = -lr*z + q(t) on [0,1], z = exp(-lr t) + sin(2t), z(0)=1, lr in {10,100} (lr*H, H=1).
Space tE_lam = (1,t,exp(-lam t)) NOT reflected (layer at t=0): MinimalSplineBasis(x, TExp(lam)),
n+2 coefficients. Rows: residual z'+lr z-q at K points + 1 IC row (z(0)=1).
Points: mid (K=n), 0mid ({0, midpoints}, K=n+1, as new-vika), q2 (K=2n), q4 (K=4n).
Grid geomspace(lr/10, 100 lr, 40) (contains lr) + search_theta.search; norms unit/raw as part A.
Appends to raw/xcheck-vika.txt (run after xcheck_vika.py)."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es24_common as E
from es24_common import C
import xcheck_vika as X


def main(ns=(8, 16, 32)):
    lines = ["", "# xcheck_vika_p2.py part B: z'=-lr z+q, z=exp(-lr t)+sin(2t), [0,1], TE unreflected, IC row"]
    for lr in (10.0, 100.0):
        q = lambda t, lr=lr: 2 * np.cos(2 * t) + lr * np.sin(2 * t)
        ops, bc, grid = [(lr, 0), (1.0, 1)], [(0., 0, 1.0)], np.geomspace(lr / 10, 100 * lr, 40)
        for n in ns:
            x = C.grid("uniform", n)
            mk = X.memo(lambda lam, x=x: E.MinimalSplineBasis(x, E.TExp(lam)))
            for sch in ("mid", "0mid", "q2", "q4"):
                for norm in ("unit", "raw"):
                    t0 = time.time()
                    d = X.scan(mk, X.cpts(x, sch), ops, q, bc, norm, grid, lr)
                    lines.append(X.fmt("B", n, sch, norm, lr, d) + f" t={time.time() - t0:.1f}s")
                    print(lines[-1], flush=True)
    with open(X.OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (8, 16, 32))
