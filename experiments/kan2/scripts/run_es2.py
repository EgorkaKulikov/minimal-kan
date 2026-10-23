"""ES2: explicit-formula recovery from data (plans/experiment-plan-ES2.md).

python run_es2.py --fam ET|EP|TE [--th 0,1,2] [--n 4,8,16] [--part x] | --smoke
"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import argparse, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es24_common as E                                # noqa: E402
import es2_stlsq as S                                  # noqa: E402
from es24_common import C, grids                       # noqa: E402

TH = {"ET": [(.5, 3.), (1., 5.), (.25, 8.)], "EP": [(2., 7.), (5., 30.)], "TE": [(3.,), (20.,)]}
AB = {"ET": (0., 4.), "EP": (0., 1.), "TE": (0., 1.)}
KS, SIG = [50, 200, 1000], [0., .01, .02, .05]


def cell(fam, th, n, K, sig, seed, with_stlsq=True):
    a, b = AB[fam]
    oh = th[1] * (b - a) / n if fam == "ET" else None
    rec = dict(exp="ES2", fam=fam, th_true=list(th), n=n, K=K, sigma=sig, seed=seed,
               omega_h=oh, exist_ok=None if oh is None else bool(oh < math.pi))
    rec["in_proven_region"] = rec["exist_ok"]     # A-20: omega*h<pi, sufficient condition S1-a
    t0 = time.perf_counter()
    try:
        Tg = E.target(fam, th, a, b)
        parts = E.data(Tg["f"], a, b, K, sig, seed)
        rec.update(E.recover(Tg, grids.uniform(n, a, b), parts))
        if with_stlsq:              # STLSQ does not depend on n: once per (th, K, sigma, seed)
            rec["stlsq"] = S.stlsq_cell(Tg, parts)
        rec["status"] = "ok"
    except Exception as ex:
        rec.update(status="error", error=f"{type(ex).__name__}: {ex}")
    rec["t_sec"] = time.perf_counter() - t0
    return rec


def show(r):
    if r["status"] != "ok":
        return print("ES2", r)
    print(f"ES2 {r['fam']}{tuple(r['th_true'])} n={r['n']} K={r['K']} sig={r['sigma']} "
          f"omega_h={r['omega_h']}: th={np.round(r['th'], 4).tolist()} e_th="
          f"{np.round(r['e_th'], 4).tolist()} evals={r['n_eval']} smin_A={r['smin_A']:.2e} "
          f"E_spl={r['E_spline_test']:.2e} t={r['t_sec']:.1f}s")
    for nm in ("s2b", "dir"):
        m = r[nm]
        print(f"  {nm}: e_al={m['e_al']:.2e} e_al_max={m['e_al_max']:.2e} E_test={m['E_test']:.2e}"
              f" E_d1={m['E_d1']:.2e} recovered={m['recovered']}")
    for vn, nm, m in [(a, b, c) for a, V in r.get("stlsq", {}).items() for b, c in V.items()]:
        print(f"  {vn}-{nm}: terms={m['n_terms']} thr={m['thr']} cls_ok={m['cls_ok']} "
              f"E_test={m['E_test']:.2e} E_d1={m['E_d1']:.2e} top={m['terms'][:3]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", default="ET")
    ap.add_argument("--th", default="")
    ap.add_argument("--n", default="4,8,16")   # A-20: n=16 added
    ap.add_argument("--part", default="")
    ap.add_argument("--K", default="")     # A-21: split of the rerun into <=7 min parts
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.smoke:      # n=16: in the plan grid since A-20
        recs = [cell("ET", (1., 5.), n, 200, .01, 1, n == 4) for n in (4, 16)]
        for r in recs:
            show(r)
        return print(f"ES2 smoke wall={time.perf_counter() - t0:.1f}s")
    ths = [TH[a.fam][int(i)] for i in a.th.split(",")] if a.th else TH[a.fam]
    ns = [int(v) for v in a.n.split(",")]
    ks = [int(v) for v in a.K.split(",")] if a.K else KS
    recs = [cell(a.fam, th, n, K, s, sd, n == ns[0]) for th in ths for K in ks
            for s in SIG for sd in E.SEEDS for n in ns]
    dt = time.perf_counter() - t0
    st = C.stamp(__file__, dict(fam=a.fam, th=ths, n=ns, K=ks, sigma=SIG, grid={
        k: [float(v[0]), float(v[-1]), len(v)] for k, v in zip("xy", E.GRID[a.fam])},
        ref=E.REF, search=E.ST.CFG, stlsq=dict(variants=S.VARIANTS, alpha=S.ALPHA, iter=S.ITER, thrs=S.THRS, lmax=S.LMAX,
        colnorm="l2", cap="K_fit-1", ntau=S.SEL.NTAU, tlo=S.SEL.TLO, tol=S.SEL.TOL), wall_s=dt))
    st.update(stochastic=True, seeds=E.SEEDS)
    for m in (E, S, S.SEL, E.ST):
        st["sha256"][Path(m.__file__).name] = E.sha(m.__file__)
    out = _P.RAW / f"ES2-{a.fam}{'-' + a.part if a.part else ''}.json"
    C.dump(out, st, recs)
    print(f"ES2 {a.fam} cells={len(recs)} errors={sum(r['status'] != 'ok' for r in recs)} "
          f"outside_proven={sum(r['exist_ok'] is False for r in recs)} "
          f"wall={dt:.1f}s wrote {out}")


if __name__ == "__main__":
    main()
