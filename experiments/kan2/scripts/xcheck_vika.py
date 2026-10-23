# -*- coding: utf-8 -*-
"""A-37 xcheck, part A: ES4(iv) residual-only criterion vs new-vika rem:ident.
f2, eps=1e-2, TE reflected, lam*=100, uniform n in {8,16,32}. Collocation per cell:
mid (1/cell), x04 (x_k+0.4h), q2 (quarter, as ES4), q4 (4/cell, (2j+1)h/8); 2 BC rows.
J(lam)=min_c||Rc-y||^2 (lstsq rcond 1e-13), no data (mu=0).
norm 'unit' = es4_lib.vp rows (colloc unit l2/sqrt(M), BC unit*W_BC); 'raw' = unscaled rows.
Grid geomspace(10,1e4,40) + search_theta.search (A-21). Verdict thresholds in VERD."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es24_common as E
import search_theta as ST
from es24_common import C, lsq
import es4_lib as L

OUT = _P.RAW / "xcheck-vika.txt"
VERD = "non-ident: median_grid J<1e-16; ident: |lam_hat/lam*-1|<0.05; else shifted"
FR = {"mid": [.5], "x04": [.4], "q2": [.25, .75], "q4": [.125, .375, .625, .875]}


def cpts(x, sch):
    x = C.np_(x)
    l, h = x[:-1], np.diff(x)
    if sch == "0mid":
        return np.concatenate([[x[0]], l + .5 * h])
    return np.sort(np.concatenate([l + s * h for s in FR[sch]]))


def Jfun(B, cp, ops, rhs, bc, norm):
    A = sum(a * lsq.design(B, cp, k) for a, k in ops)
    r = np.broadcast_to(np.asarray(rhs(cp), float), (len(cp),))
    Ab = np.stack([lsq.design(B, [t0], k)[0] for t0, k, _ in bc])
    vb = np.array([v for *_, v in bc], float)
    if norm == "unit":
        nr = np.linalg.norm(A, axis=1) * math.sqrt(len(cp))
        nb = np.linalg.norm(Ab, axis=1) / L.W_BC
    else:
        nr, nb = np.ones(len(cp)), np.ones(len(bc))
    R = np.vstack([A / nr[:, None], Ab / nb[:, None]])
    y = np.concatenate([r / nr, vb / nb])
    c = np.linalg.lstsq(R, y, rcond=1e-13)[0]
    return float(np.sum((R @ c - y) ** 2)), R.shape


def scan(mk, cp, ops, rhs, bc, norm, grid, lt):
    J = lambda th: Jfun(mk(float(th[0])), cp, ops, rhs, bc, norm)[0]
    sh = Jfun(mk(lt), cp, ops, rhs, bc, norm)[1]
    V = np.array([J([g]) for g in grid])
    th, jh, nev = ST.search(J, "TE", (grid,), E.feasible)
    d = dict(rows=sh[0], ncoef=sh[1], lam_grid=float(grid[np.argmin(V)]), Jmin_grid=float(V.min()),
             Jmax_grid=float(V.max()), med=float(np.median(V)), f0=float(np.mean(V < 1e-16)),
             lJmax=float(grid[np.argmax(V)]), lam_hat=float(th[0]), J_hat=float(jh), J_true=J([lt]), nev=nev)
    d["verdict"] = ("non-ident" if d["med"] < 1e-16 else
                    "ident" if abs(d["lam_hat"] / lt - 1) < .05 else "shifted")
    return d


def fmt(tag, n, sch, norm, lt, d):
    return (f"{tag} n={n:2d} sch={sch:4s} norm={norm:4s} rows={d['rows']:3d} ncoef={d['ncoef']:3d} "
            f"lam*={lt:g} lam_hat={d['lam_hat']:.6g} lam_grid={d['lam_grid']:.4g} J_hat={d['J_hat']:.6e} "
            f"J*={d['J_true']:.6e} ratio={d['J_hat'] / d['J_true']:.6f} Jmin_g={d['Jmin_grid']:.3e} Jmax_g={d['Jmax_grid']:.3e} at={d['lJmax']:.4g} med={d['med']:.2e} f0={d['f0']:.2f} "
            f"nev={d['nev']} -> {d['verdict']}")


def memo(f):
    c = {}
    def g(lam):
        if lam not in c:
            c[lam] = f(lam)
        return c[lam]
    return g


def main(ns=(8, 16, 32)):
    eps, lt = 1e-2, 100.0
    P = L.prob("f2", eps)
    ops, grid = [(1.0, 1), (-eps, 2)], np.geomspace(10, 1e4, 40)
    lines = [f"# xcheck_vika.py part A: f2 eps={eps}, TE reflected, {VERD}"]
    j0 = Jfun(P["mk"](np.array([lt])), P["cp"], ops, P["f"], P["bc"], "unit")[0]
    j1 = L.vp(P, np.array([lt]), None, 0)[0]
    lines.append(f"# sanity n=32 q2 unit: Jfun(lam*)={j0:.6e} es4_lib.vp(lam*)={j1:.6e}")
    for n in ns:
        x = C.grid("uniform", n)
        mk = memo(lambda lam, x=x: C.basis("TE", x, {"lam": lam}))
        for sch in ("mid", "x04", "q2", "q4"):
            for norm in ("unit", "raw"):
                t0 = time.time()
                d = scan(mk, cpts(x, sch), ops, P["f"], P["bc"], norm, grid, lt)
                lines.append(fmt("A", n, sch, norm, lt, d) + f" t={time.time() - t0:.1f}s")
                print(lines[-1], flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (8, 16, 32))
