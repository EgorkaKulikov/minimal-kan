"""EQ1 runner (plans/experiment-plan-EQ1.md, sec. 7).

python run_eq1.py --part a|b|c|smoke [--n n] [--limit k]
-> experiments/raw/kan2/EQ1-<part>[-n<n>][-probe].json (smoke: EQ1-smoke.txt)."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
from eq_common import ROOT, VARS, DT, Cell, setup, train, metrics, spectrum, stamp  # noqa
import eq1_reg  # noqa

TG, GN, OPT = ("f1", "f2", "f3"), ("B", "T2"), ("gd_own", "gd_common", "adam")
_bas, _grp = {}, {}


def bas(gen, n):
    if (gen, n) not in _bas:
        _bas[(gen, n)] = setup(gen, n)
    return _bas[(gen, n)]


def group(gen, n, Km, sg, f):
    key = (gen, n, Km, sg, f)
    if key not in _grp:
        B, L = bas(gen, n)
        cl, V = Cell(B, f, n, math.ceil(Km * B.n_basis), sg, 1), {}
        sv = torch.linalg.svdvals(cl.G)   # A-19: numerical rank G, threshold 1e-10*smax
        cl.rank = int((sv > 1e-10 * sv[0]).sum())
        for var, (Lam, A) in L.items():
            H = Lam.T @ cl.G @ Lam
            V[var] = (Lam, A, torch.linalg.pinv(Lam), H, Lam.T @ cl.b) + spectrum(H)
        _grp[key] = cl, V
    return _grp[key]


def settings(part):   # (n, K/N, sigma, opt, init_mode, init_seed, eta_factor, targets)
    S = []
    if part == "a":
        S += [(n, 2, 0., o, "A", None, .9, TG) for n in (5, 10, 20) for o in OPT]
        S += [(10, k, 0., o, "A", None, .9, TG) for k in (1, 8) for o in OPT]
        S += [(10, 2, s, o, "A", None, .9, TG) for s in (.01, .05) for o in OPT]
        S += [(10, 2, 0., o, "B", d, .9, TG) for o in OPT for d in range(1, 6)]
        S += [(n, 2, 0., "gd_own", "A", None, q, ("f2",)) for n in (5, 10, 20) for q in (1.05, .95)]
    if part == "c":
        S += [(n, .5, s, o, "A", None, .9, TG) for n in (5, 10, 20) for s in (0., .01)
              for o in ("gd_own", "adam")]
        S += [(10, .5, 0., o, "B", d, .9, TG) for o in ("gd_own", "adam") for d in range(1, 6)]
    if part == "smoke":
        S += [(10, 2, 0., o, "A", None, .9, ("f2",)) for o in ("gd_own", "adam")]
    return S


def run(S, gen, f, var, steps=20000, doubled=False):
    n, Km, sg, opt, mode, seed, q, _ = S
    cl, V = group(gen, n, Km, sg, f)
    Lam, A, Lp, H, g, lm, lmin = V[var]
    eta = None if opt == "adam" else q * 2 / (max(V[u][5] for u in VARS) if opt == "gd_common" else lm)
    v0 = None
    if mode == "B":
        gen_ = torch.Generator().manual_seed(seed)
        v0 = Lp @ (1e-2 * torch.randn(Lam.shape[0], dtype=DT, generator=gen_))
    ref = cR = None
    if cl.K < cl.B.shape[1] or cl.rank < cl.B.shape[1]:   # A-19: implicit GD limit (Q5-a)
        Gv = cl.B @ Lam
        Gp = torch.linalg.pinv(Gv, rtol=1e-5)   # sigma(Gv)^2: threshold 1e-10 as for rank G
        cR = Lam @ (Gp @ cl.y)
        ref = cR if v0 is None else Lam @ (Gp @ cl.y + v0 - Gp @ (Gv @ v0))
    v, st = train(cl, Lam, H, g, opt, eta, steps, v0, ref=ref)
    r = dict(generator=gen, target=f, n=n, N=Lam.shape[0], M=Lam.shape[1], variant=var, K=cl.K,
             K_val=cl.Kv, data_seed=cl.data_seed, noise_seed=1, sigma=sg, optimizer=opt, eta=eta,
             eta_factor=q, init_mode=mode, init_seed=seed, reg="none", lambda_max=lm,
             lambda_min_pos=lmin, E_lsq=cl.E_lsq, budget_doubled=doubled, **st,
             **metrics(cl, var, Lam, A, v, Lp))
    r.update(rank_G=cl.rank, ref_kind="c_lsq" if ref is None else "c_R" if v0 is None else "c_R+ker")
    if ref is not None:   # A-19: dist/stop vs implicit limit; dist to c_min kept
        r.update(E_cmin=cl.E_lsq, E_cR=cl.err(cR), E_ref=cl.err(ref), dist_cR=cl.dist(Lam @ v, cR),
                 dist_cmin=r["dist"], dist=cl.dist(Lam @ v, ref))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--n", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rankdef", action="store_true")   # A-19
    a = ap.parse_args()
    ranks = None
    if a.part == "b":
        eq1_reg.bas = bas
        out = eq1_reg.part_b(a.n)
    else:
        jobs = [(S, g, f, v) for S in settings(a.part) if a.n in (None, S[0])
                for g in GN for f in S[7] for v in VARS][:a.limit]
        if a.rankdef:   # A-19: rank G of all part-a cells; rerun only cells with rank G < N
            cl_ = lambda j: group(j[1], *j[0][:3], j[2])[0]
            ranks = sorted({(j[1], j[0][0], cl_(j).K, cl_(j).rank, cl_(j).B.shape[1]) for j in jobs})
            jobs = [j for j in jobs if cl_(j).rank < cl_(j).B.shape[1]]
        out = [dict(part=a.part, **run(*j)) for j in jobs]
        el = [i for i, j in enumerate(jobs) if j[0][6] == .9]
        for r in out:   # A-18: GD-common, rank N, dist>1e-6 at budget end
            r["not_reached"] = (r["optimizer"] == "gd_common" and r["variant"] != "nodes"
                                and r["stop_reason"] == "max_steps" and r["dist"] > 1e-6)
        nr = [i for i, r in enumerate(out) if r["not_reached"]]
        if a.part in "ac" and el and not a.limit and not a.rankdef:
            for i in np.random.default_rng(2026).choice(el, round(.1 * len(el)), replace=False):
                out.append(dict(part=a.part, doubled_for="random", **run(*jobs[i], steps=40000, doubled=True)))
            for i in (np.random.default_rng(2027).choice(nr, max(1, round(.1 * len(nr))), replace=False) if nr else []):
                out.append(dict(part=a.part, doubled_for="not_reached", **run(*jobs[i], steps=40000, doubled=True)))
    sfx = (f"-n{a.n}" if a.n else "") + ("-probe" if a.limit else "") + ("-rankdef" if a.rankdef else "")
    p = _P.RAW / f"EQ1-{a.part}{sfx}"
    if a.part == "smoke":
        ks = ("generator", "variant", "optimizer", "M", "E", "E_lsq", "dist", "steps", "stop_reason",
              "k_tol", "time_s", "d_rel", "delta_nod")
        rows = ["\t".join(ks)] + ["\t".join(f"{r[k]:.3e}" if isinstance(r[k], float) else str(r[k])
                                            for k in ks) for r in out]
        p.with_suffix(".txt").write_text("\n".join(rows) + "\n")
        print("\n".join(rows))
    else:
        p.with_suffix(".json").write_text(json.dumps(dict(stamp=stamp(), args=vars(a), runs=out, ranks=ranks)))
        print(p.with_suffix(".json"), len(out), "records")


if __name__ == "__main__":
    main()
