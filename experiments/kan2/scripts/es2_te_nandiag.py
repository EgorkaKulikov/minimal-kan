"""ES2-TE: diagnosis of NaN in s2b (one-off). Writes experiments/kan2/raw/ES2-TE-nan-diag.txt.

python es2_te_nandiag.py [suffix]   # suffix '' -> ES2-TE-t{0,1}.json
"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es24_common as E                                # noqa: E402
from es24_common import C, grids, lsq                  # noqa: E402

RAW = _P.RAW
LMAX = math.log(np.finfo(float).max)                   # 709.78


def isnan_rec(r):
    return not all(np.isfinite(r["s2b"]["al"]))


def main():
    sfx = sys.argv[1] if len(sys.argv) > 1 else ""
    out = []
    pr = lambda *a: out.append(" ".join(str(v) for v in a))   # noqa: E731
    pr(f"# ES2-TE s2b NaN diagnosis; log(DBL_MAX)={LMAX:.2f}")
    picks = []
    for t in (0, 1):
        R = json.load(open(RAW / f"ES2-TE-t{t}{sfx}.json"))["records"]
        tab = {}
        for r in R:
            omax = (r["n"] - 1) / r["n"]                     # o_k = x_k, k<=n-1 on [0,1]
            key = (r["th"][0] * omax > LMAX, isnan_rec(r))
            tab[key] = tab.get(key, 0) + 1
        bad = [r for r in R if isnan_rec(r)]
        ok = [r for r in R if not isnan_rec(r)]
        pr(f"t{t}: records={len(R)} nan_s2b={len(bad)} nan_dir="
           f"{sum(not all(np.isfinite(r['dir']['al'])) for r in R)}")
        pr(f"  (lam_hat*o_max>LMAX, s2b NaN) -> count: {sorted(tab.items())}")
        if bad:
            pr(f"  lam_hat: NaN min={min(r['th'][0] for r in bad):.2f}; "
               f"finite max={max(r['th'][0] for r in ok):.2f}; th_true={R[0]['th_true']}")
            pr(f"  NaN records: lam_hat/th_true min="
               f"{min(r['th'][0] / r['th_true'][0] for r in bad):.1f}, e_th min="
               f"{min(r['e_th'][0] for r in bad):.1f}, dir recovered="
               f"{sum(r['dir']['recovered'] for r in bad)}")
            picks += [(t, r) for r in sorted(bad, key=lambda r: r["th"][0])[:1]]
            picks += [(t, r) for r in bad if r["n"] == 4][:1]
    for t, r in picks[:3]:
        th, a, b = tuple(r["th_true"]), 0., 1.
        Tg = E.target("TE", th, a, b)
        fit, val, test = E.data(Tg["f"], a, b, r["K"], r["sigma"], r["seed"])
        lam = np.array(r["th"])
        B = E.mk_plain("TE", grids.uniform(r["n"], a, b))(lam)
        ct, _ = lsq.fit_edge(B, *fit)
        A, o = (C.np_(v) for v in B.chain_columns())
        c = C.np_(ct)
        T = np.linspace(a, b, 7)
        P = E.phimat("TE", lam, T)
        pr(f"\ncell t{t} n={r['n']} K={r['K']} sig={r['sigma']} seed={r['seed']} "
           f"lam_hat={lam[0]:.4f} (stored s2b al={r['s2b']['al']})")
        with np.errstate(all="ignore"):
            for k in range(A.shape[0]):
                Q = E.phimat("TE", lam, T - o[k])
                Mk = np.linalg.lstsq(P, Q, rcond=None)[0]
                be = np.linalg.solve(A[k], c[k:k + 3])
                al = Mk @ be
                pr(f"  k={k} o_k={o[k]:.4f} lam*o_k={lam[0] * o[k]:8.2f} "
                   f"inf(phi(T-o_k))={int(np.isinf(Q).sum())} nan(M_k)="
                   f"{int(np.isnan(Mk).sum())} smin(A_k)="
                   f"{np.linalg.svd(A[k], compute_uv=False)[-1]:.3e} beta={np.round(be, 4).tolist()}"
                   f" alpha_k={np.array2string(al, precision=3)}")
            al = E.s2b(B, ct, "TE", lam)[0]
        pr(f"  s2b (current es24_common) al={al.tolist()}")
    (RAW / f"ES2-TE-nan-diag{sfx}.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out[-30:]))


if __name__ == "__main__":
    main()
