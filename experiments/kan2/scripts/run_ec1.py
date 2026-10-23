"""EC1 (plan experiment-plan-EC.md §1; A-28, A-29): N_tol(tau) of E, E_d1, E_d2 on the ES1 test grid per
target x parametrization; noisy theta-hat branch spec_hat_n (ec1_dense, --hatn); H-EC1 labels, dense n (ec1_dense);
resumable cache per config hash (dense records in the pair file); out raw/EC1-<part>.json."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ec1_common as G                                   # noqa: E402
import ec1_rules as Q                                    # noqa: E402
import ec1_dense as D  # noqa: E402  A-29
import ec1_util as U                                     # noqa: E402
S = Path(__file__).resolve().parent
RAW, REPO, VER, INF = _P.RAW, _P.REPO, "ec1-v1", float("inf")
FILES = ["experiments/kan2/scripts/%s.py" % m for m in
         "run_ec1 ec1_common ec1_util ec1_rules ec1_dense es24_common es_common es_exact search_theta".split()] + \
        ["src/minimal_kan/kan2/%s.py" % m for m in "basis families generating lsq grids competitors".split()]
KIND, DLT = {p[0]: p[1] for p in G.PARS}, {p[0]: p[2] for p in G.PARS}


def run_pair(T, kind, dl, tf, tt, y, levels, ys=None):   # ys: noisy data of the theta search (A-29 (a))
    recs, hat = [], None
    if ys is not None:                 # A-30: one theta-hat search per data seed on the coarse grid n=4 (as ES2)
        x = G.grids.uniform(4, T["a"], T["b"])
        try:
            th, v, nev = G.E.search(lambda z: G.resid(T["mk"](z, x), tf, ys), T["fam"])
            hat = (th, dict(search_val=v, n_eval=nev, search_n=4))
        except Exception as e:         # recorded on every level below, not dropped
            hat = e
    for L in levels:
        t0, th, ex = time.time(), T["th"] * (1 + dl), {}
        try:
            if kind == "spec_hat":     # A-21 on the same (noisy) fit data; N_par = n + 2 + dim theta
                n = L - 2 - len(T["th"])
                if n < 3:
                    continue
                if isinstance(hat, Exception):
                    raise hat
                if hat is not None:    # A-30: theta-hat of this data seed on all levels; fit on exact y
                    th, ex = hat[0], dict(hat[1])
                else:
                    x = G.grids.uniform(n, T["a"], T["b"])
                    th, v, nev = G.E.search(lambda z: G.resid(T["mk"](z, x), tf, y if ys is None else ys), T["fam"])
                    ex = dict(search_val=v, n_eval=nev)
            m = G.make(kind, L, T, th)
            if m is None:
                continue
            r = dict(G.cell(m[0], T, tf, tt), N=m[1], n=m[2])
        except Exception as e:         # recorded, not dropped
            r = dict(E=INF, E_d1=INF, E_d2=INF, error=repr(e)[:200], N=L, n=None)
        recs.append(dict(r, L=L, aux=L not in G.LEVELS, th=np.asarray(th, float).tolist(),
                         t=time.time() - t0, **ex))
    return recs


def summarize(recs, kind, T):
    if kind == "spec_hat_n":                     # A-29 (a): median over data seeds
        return D.seed_median([summarize([r for r in recs if r.get("seed") == s], "spec_hat", T)
                              for s in D.SEEDS])
    off = 2 + len(T["th"]) if kind == "spec_hat" else G.OFF.get(kind)
    nmx, out = next((r["n"] for r in recs if r["L"] == G.NMAX and r["n"]), None), {}
    for key, taus in G.TAU.items():
        Cc, p = G.rate(recs, key)
        for tau in taus:
            N, why = G.n_tol(recs, key, tau)
            out["%s@%g" % (key, tau)] = dict(
                N_tol=N, N_tol_strict=Q.n_tol_strict(recs, key, tau), unreached=why,
                ill_cond=G.ill_flag(recs, key, tau, N, why), C=Cc, p=p, forecast=G.forecast(Cc, p, tau, off),
                forced_unreached=Q.forced(recs, key, tau, Cc, p, nmx, G.AUX))
    return out


def line(pr):
    s = " ".join(f"{k}: N={v['N_tol']}/{v['N_tol_strict']}{'/' + v['unreached'] if v['unreached'] else ''}"
                 f"{' IC' if v['ill_cond'] else ''}{' FU' if v['forced_unreached'] else ''}"
                 for k, v in pr["summary"].items() if k in ("E@0.01", "E@0.0001", "E@1e-06"))
    return f"{pr['target']:9s} {pr['par']:14s} wall={pr['wall']:5.1f}s | " + s


def load(ts, nm, kind, dl, T, tf, tt, cache):
    """Cached pair (resume). spec_hat_n (A-29 (a)): theta-hat searched on noisy data (D.noisy, data seeds D.SEEDS),
    coefficients and E on exact data; records of all seeds in one pair file."""
    y = T["f"](tf)
    key = hashlib.sha256(json.dumps([VER, ts, nm, G.LEVELS, G.AUX, len(tf), len(tt)] + D.keyx(kind)
                                    + (["A-30"] if kind == "spec_hat_n" else [])).encode()
                         ).hexdigest()[:16]
    f = cache / f"{key}.json"
    if f.exists():
        pr = json.loads(f.read_text())
    else:
        t0, lv = time.time(), sorted(set(G.LEVELS) | set(G.AUX))
        recs = (run_pair(T, kind, dl, tf, tt, y, lv) if kind != "spec_hat_n" else
                [dict(r, seed=s) for s in D.SEEDS for r in run_pair(T, "spec_hat", dl, tf, tt, y, lv, D.noisy(y, s))])
        pr = dict(target=ts, par=nm, key=key, records=recs, wall=time.time() - t0)
        f.write_text(json.dumps(pr, default=float))
    pr["summary"] = summarize(pr["records"], kind, T)
    return pr, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--pars", nargs="+", default=list(KIND))
    ap.add_argument("--hatn", nargs="*", default=[])          # A-29 (a): targets of the spec_hat_n branch
    ap.add_argument("--seeds", nargs="+", type=int, default=list(D.SEEDS))   # data seeds of spec_hat_n
    ap.add_argument("--out")
    a = ap.parse_args()
    D.SEEDS = tuple(a.seeds)
    out = Path(a.out) if a.out else RAW / f"EC1-{a.part}.json"
    cache = out.parent / "EC1-cache"
    cache.mkdir(parents=True, exist_ok=True)
    pairs, ctx = [], {}
    for ts in a.targets:
        T = G.target(ts)
        tf, tt = G.grids_for(T)
        for nm in a.pars:
            kind, dl = KIND[nm], DLT.get(nm, 0.)
            if (kind.startswith("spec_hat") and T["fam"] not in G.E.GRID) or (kind == "spec_hat_n" and ts not in a.hatn):
                continue                                      # A-28 (b); A-29 (a)
            pr, f = load(ts, nm, kind, dl, T, tf, tt, cache)
            print(line(pr), flush=True)
            pairs.append(pr)
            ctx[(ts, nm)] = (T, tf, tt, kind, dl, pr, f)
    idx = {(p["target"], p["par"]): p["summary"] for p in pairs}
    cens = D.classify(idx, D.fitter(ctx, G), G.LEVELS, G.censor)   # A-29 (b), (d); m2-r3
    for c in ctx.values():                                      # dense-n records -> pair cache
        if c[5].pop("_dirty", None):
            c[6].write_text(json.dumps({k: v for k, v in c[5].items() if k != "summary"}, default=float))
    print(D.report(cens), flush=True)
    rk = "seeds" if any(p["par"] == "spec_hat_n" for p in pairs) else "none"
    out.write_text(json.dumps(dict(stamp=U.stamp(" ".join(sys.argv), REPO, FILES), replicate_kind=rk,
                                   replicate_note="data seeds %s (ES2 noise sigma=%g): theta-hat search of spec_hat_n"
                                   % (list(D.SEEDS), D.SIG) if rk == "seeds" else "",
                                   params=dict(levels=G.LEVELS, aux=G.AUX, tau=G.TAU, version=VER, sigma=D.SIG,
                                               seeds=list(D.SEEDS)),
                                   pairs=pairs, censor=cens), indent=1, default=float))
    print("WROTE", out, "pairs", len(pairs), "censor", len(cens))


if __name__ == "__main__":
    main()
