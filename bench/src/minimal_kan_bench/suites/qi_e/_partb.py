"""EQ1 part b for one group (n, K/N, sigma, generator, target, noise seed): regularised minimisers by direct
solves and the GD controls (port of experiments/kan2/scripts/eq1_reg.part_b, plan sec. 2, 7, A-19)."""
from __future__ import annotations

import torch

from ._core import DT, VARS, Cell, spectrum, train
from ._run import bas

MU = (1e-6, 1e-4, 1e-2)
ST = [(10, k, s) for k in (.5, 1, 2) for s in (.01, .05)] + [(5, 1, .01), (20, 1, .01)]


def group_b(n, Km, sg, gen, f, ns, controls=True):
    import math
    Bs, L = bas(gen, n)
    N = Bs.n_basis
    cl = Cell(Bs, f, n, math.ceil(Km * N), sg, ns)
    G, b, sol = cl.G, cl.b, [("coef", "none", None, None, cl.c_lsq, None)]
    sol += [("coef", "l2", "I", m, torch.linalg.solve(G + 2 * m * torch.eye(N, dtype=DT), b), None) for m in MU]
    for Dk in ("D1", "D2"):
        Dc = torch.diff(torch.eye(N, dtype=DT), n=int(Dk[1]), dim=0)
        sol += [("coef", Dk + "c", Dk, m, torch.linalg.solve(G + 2 * m * Dc.T @ Dc, b), None) for m in MU]
    for k in VARS[1:]:
        Lam = L[k][0]
        M = Lam.shape[1]
        D = torch.eye(M, dtype=DT) - torch.diag(torch.ones(M - 1, dtype=DT), -1)
        D2 = torch.diff(torch.eye(M, dtype=DT), n=2, dim=0)
        D1 = torch.diff(torch.eye(M, dtype=DT), n=1, dim=0)
        PEN = (("I", torch.eye(M, dtype=DT)), ("diff", D.T @ D), ("D1", D1.T @ D1))
        for Dk, DD in PEN + ((("D2", D2.T @ D2),) if k in ("theta", "interp") else ()):
            if k != "nodes" and (Dk == "I" or k == "theta") and Dk in ("I", "diff"):
                Q = Lam @ torch.linalg.solve(DD, Lam.T)
                sol += [("coef", "R_" + k, Dk, m, Q @ torch.linalg.solve(G @ Q + 2 * m * torch.eye(N, dtype=DT), b), None)
                        for m in MU]
            H, g = Lam.T @ G @ Lam, Lam.T @ b
            for m in MU:
                v = torch.linalg.solve(H + 2 * m * DD, g)
                sol.append((k, {"I": "l2", "D2": "D2v", "D1": "D1v"}.get(Dk, "Dv"), Dk, m, Lam @ v, None))
                if ns == 1 and Km == .5 and sg == .01 and k != "nodes" and Dk in ("I", "diff"):
                    sol[-1] = sol[-1][:5] + ((H + 2 * m * DD, g, Lam),)
        sol.append((k, "none", None, None,
                    Lam @ torch.linalg.lstsq(cl.B @ Lam, cl.y[:, None], driver="gelsd").solution[:, 0], None))
    out = []
    for var, reg, Dk, m, c, ctl in sol:
        r = dict(part="b", generator=gen, target=f, n=n, N=N, variant=var, K=cl.K, K_val=cl.Kv,
                 data_seed=cl.data_seed, noise_seed=ns, sigma=sg, reg=reg, D_kind=Dk, mu=m, E=cl.err(c),
                 E_deriv=cl.err(c, 1), val=cl.val(c), dist=cl.dist(c), E_lsq=cl.E_lsq)
        if ctl is not None and controls:
            Hr, g, Lam = ctl
            v, st = train(cl, Lam, Hr, g, "gd_own", .9 * 2 / spectrum(Hr)[0], 200000, ref=c)
            r.update(ctrl_dist=cl.dist(Lam @ v, c), **st)
        out.append(r)
    cs = {x[:4]: x[4] for x in sol}
    for r in out:
        k2 = ("coef", "R_" + r["variant"], r["D_kind"], r["mu"])
        if r["reg"] in ("l2", "Dv") and k2 in cs:
            r["dist_pair"] = cl.dist(cs[(r["variant"], r["reg"], r["D_kind"], r["mu"])], cs[k2])
    grp = {}
    for r in out:
        grp.setdefault((r["variant"], r["reg"], r["D_kind"]), []).append(r)
    for rs in grp.values():
        best = min(rs, key=lambda r: r["val"])
        for r in rs:
            r["mu_selected"] = r is best
    return out
