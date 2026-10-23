"""A-21 smoke: pre-A-21 search ("grid") vs A-21 search ("a21") on the validation cells.

python smoke_a21.py a|b|c   (output appended to experiments/kan2/raw/ES24-A21-smoke.txt via tee -a)
a: ES4 negative control f2 eps=1e-2 uniform and ET, ES4 seed block timing (f2, sigma=.01)
b: ES2 sigma=0 cells of val_es24_r1.txt [8], seed 1
c: STLSQ (A-21 cap) on ET(1,5), sigma=0, seed 1
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es24_common as E                                # noqa: E402
import es4_lib as L                                    # noqa: E402
import es2_stlsq as S                                  # noqa: E402
import run_es2 as R                                    # noqa: E402

ES2_CELLS = [("ET", (.5, 3.), 4, 200), ("ET", (.25, 8.), 4, 200), ("EP", (5., 30.), 4, 1000),
             ("TE", (3.,), 16, 200), ("ET", (1., 5.), 16, 200)]


def part_a():
    for pid, eps in (("f2", 1e-2), ("ET", None)):
        P = L.prob(pid, eps, "uniform")
        Jf = lambda th: L.vp(P, th, None, 0.)[0]
        for mode in ("grid", "a21"):
            E.SEARCH, t0 = mode, time.perf_counter()
            th, J, nev = E.search(Jf, P["fam"])
            q = E.ST.quality(Jf, J, P["th"])
            print(f"[a] neg {pid} eps={eps} uniform {mode}: th={np.round(th, 6).tolist()} "
                  f"e_th={np.round(np.abs(th / P['th'] - 1), 6).tolist()} J={J:.6e} "
                  f"J*={q['crit_true']:.6e} ok={q['search_ok']} evals={nev} "
                  f"t={time.perf_counter() - t0:.2f}s", flush=True)
    P = L.prob("f2", 1e-2, "uniform")
    parts = E.data(P["u"], P["a"], P["b"], 200, .01, 1, float(abs(P["u"](P["T"])).max()))
    for mode in ("grid", "a21"):
        E.SEARCH, t0, out = mode, time.perf_counter(), []
        Lv = E.val_loss(P["mk_est"], *parts[:2])
        th, v, _ = E.search(Lv, P["fam"])
        out.append(f"m2 lam={th[0]:.5g} ok={E.ST.quality(Lv, v, P['th'])['search_ok']}")
        for mu in (1., 100.):
            Jm = lambda th: L.vp(P, th, parts[0], mu)[0]
            th, J, _ = E.search(Jm, P["fam"])
            out.append(f"m3(mu={mu:g}) lam={th[0]:.5g} ok={E.ST.quality(Jm, J, P['th'])['search_ok']}")
        print(f"[a] ES4 f2 block s=.01 seed1 (m2+2*m3) {mode}: {'; '.join(out)} "
              f"t={time.perf_counter() - t0:.2f}s", flush=True)


def part_b():
    for fam, th, n, K in ES2_CELLS:
        for mode in ("grid", "a21"):
            E.SEARCH = mode
            r = R.cell(fam, th, n, K, 0., 1, False)
            if r["status"] != "ok":
                print("[b]", fam, th, n, mode, r.get("error"), flush=True)
                continue
            print(f"[b] {fam}{th} n={n} K={K} s=0 seed1 {mode}: th={np.round(r['th'], 5).tolist()} "
                  f"e_th={np.round(r['e_th'], 5).tolist()} crit={r['crit_hat']:.2e} "
                  f"crit*={r['crit_true']:.2e} ok={r['search_ok']} rec s2b/dir="
                  f"{r['s2b']['recovered']}/{r['dir']['recovered']} evals={r['n_eval']} "
                  f"t={r['t_sec']:.2f}s", flush=True)


def part_c():
    a, b = R.AB["ET"]
    Tg = E.target("ET", (1., 5.), a, b)
    for K in (50, 200):
        parts = E.data(Tg["f"], a, b, K, 0., 1)
        t0 = time.perf_counter()
        o = S.stlsq_cell(Tg, parts)
        for st, m in o.items():
            print(f"[c] STLSQ ET(1,5) K={K} K_fit={len(parts[0][0])} s=0 {st}: "
                  f"terms={m['n_terms']} cls_ok={m['cls_ok']} "
                  f"und_before_cap={m['underdetermined_before_cap']} thr={m['thr']} "
                  f"E_test={m['E_test']:.2e} top={m['terms'][:3]}", flush=True)
        print(f"[c] t={time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:] or "abc":
        {"a": part_a, "b": part_b, "c": part_c}[p]()
