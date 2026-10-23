# -*- coding: utf-8 -*-
"""EX1 runner (plan -EX.md §1, -EX-p2; A-41, A-45): RBF-w scan on EC1 targets/levels; spec sides from frozen
raw/EC1-all.json; theta-hat_n cells: RBF-w with c chosen on noisy validation of the same data seed (RBFw_n, M3);
cells, dense n, sign test: ex1_cells. Control RBF c=1 = EC1-all.json (assert). Out raw/EX1-<part>.json + stamp."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import argparse, json, math, sys, time
from collections import Counter
from pathlib import Path
S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import ec1_common as G                                   # noqa: E402
import ec1_dense as D                                    # noqa: E402
import ec1_util as U                                     # noqa: E402
from ex1_cells import cells  # noqa: E402
import ex1_rbfw as X                                     # noqa: E402
from run_ec1 import summarize, KIND, DLT                 # noqa: E402
from minimal_kan.kan2.competitors import GaussianRBFBasis as RBF     # noqa: E402
RAW, REPO = _P.RAW, _P.REPO
TG = ["f2:0.01", "f2:0.001", "ET:0.5,3", "ET:1,5", "EP:2,7", "TE:20", "es3b", "es3a:0.01", "es3c", "es3d"]
SIDES = ("spec+0.05", "spec-0.05", "spec_hat", "spec_hat_n")
FILES = ["experiments/kan2/scripts/%s.py" % m for m in
         "run_ex1 ex1_rbfw run_ec1 ec1_common ec1_util ec1_rules ec1_dense".split()] + \
        ["src/minimal_kan/kan2/%s.py" % m for m in "basis families lsq grids competitors".split()]


def scan(ts, T, tf, tv, tt, cache, seed=None):
    f = cache / (ts.replace(":", "_").replace(",", "_") + ("_s%d" % seed if seed else "") + ".json")
    if f.exists():
        return json.loads(f.read_text())
    lv = sorted(set(G.LEVELS) | set(G.AUX))
    recs = [r for r in (X.record(T, L, tf, tv, tt, L not in G.LEVELS, seed) for L in lv) if r]
    f.write_text(json.dumps(recs, default=float))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--targets", nargs="+", default=TG)
    ap.add_argument("--ec1", default=str(RAW / "EC1-all.json"))
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out) if a.out else RAW / f"EX1-{a.part}.json"
    cache = out.parent / ("EX1-cache" if out.parent == RAW else "EX1-cache-probe")
    cache.mkdir(parents=True, exist_ok=True)
    P1 = {(p["target"], p["par"]): p for p in json.load(open(a.ec1))["pairs"]}
    pairs, cens, ctl = [], [], []
    for ts in a.targets:
        T = G.target(ts)
        tf, tt = G.grids_for(T)
        tv = X.val_grid(T)
        X.check_grids(tv, tf, tt)
        t0 = time.time()
        recs = scan(ts, T, tf, tv, tt, cache)
        Sx = summarize(recs, "RBFw", T)
        wall = time.time() - t0
        pairs.append(dict(target=ts, par="RBFw", records=recs, summary=Sx, wall=wall))
        r1 = next(r for r in P1[(ts, "RBF")]["records"] if r["N"] == 16 and not r["aux"])
        e1 = U.cell(RBF(16, T["a"], T["b"]), T, tf, tt)["E"]
        ctl.append(dict(target=ts, E=e1, E_ec1=r1["E"], rel=abs(e1 / r1["E"] - 1)))
        assert ctl[-1]["rel"] < 1e-9, ctl[-1]
        Sxn = None
        if (ts, "spec_hat_n") in P1:                             # A-45 (M3)
            rn = {q: scan(ts, T, tf, tv, tt, cache, q) for q in D.SEEDS}
            Sxn = D.seed_median([summarize(rn[q], "RBFw", T) for q in D.SEEDS])
            pairs.append(dict(target=ts, par="RBFw_n", records=[dict(r, seed=q) for q in D.SEEDS for r in rn[q]], summary=Sxn))
        cens += cells(ts, T, tf, tv, tt, Sx, P1, Sxn)
        print(f"{ts:9s} RBFw wall={wall:.1f}s c_edge={sum(r['c_edge'] for r in recs)}/{len(recs)} "
              f"ill={sum(bool(r.get('ill_cond')) for r in recs)} control_rel={ctl[-1]['rel']:.1e} | " +
              " ".join(f"{k}:{v['N_tol']}/{v['N_tol_strict']}{' FU' if v['forced_unreached'] else ''}"
                       for k, v in Sx.items() if k in ("E@0.0001", "E@1e-06")), flush=True)
    h = [e for e in cens if e["role"] == "hyp"]
    print("H-EC1-RBF cells %d %s" % (len(h), dict(Counter(e["excl"] or e["outcome"] for e in h))), flush=True)
    out.write_text(json.dumps(dict(exp="EX1", part=a.part, stamp=U.stamp(" ".join(sys.argv), REPO, FILES),
                                   replicate_kind="seeds" if any("sign" in e for e in cens) else "none",
                                   params=dict(levels=G.LEVELS, aux=G.AUX, tau=G.TAU, c_grid=X.CG, tie=X.TIE,
                                               val_grid="a+(i+1/3)(b-a)/1000 (+500/layer)", rcond=1e-13),
                                   control_rbf_c1=ctl, pairs=pairs, censor=cens), indent=1, default=float))
    print("WROTE", out, "cells", len(cens))


if __name__ == "__main__":
    main()
