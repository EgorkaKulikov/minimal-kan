"""A-23 smoke: STLSQ grid vs oracle dictionary (output: raw/probe/ES24-A23-smoke.txt).

ET(1,5) sigma=0 and 0.01, EP(5,30) sigma=0, TE(20) sigma=0; n=4, K=200, seed 1; full ES2 cell.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es2_stlsq as S                                  # noqa: E402
import run_es2 as R                                    # noqa: E402

F = lambda m: f"n={m['n_terms']} tau={m['tau_sel']:.2e} cls={m['cls_ok']} E={m['E_test']:.2e}"
print(f"== A-23 smoke: variants={S.VARIANTS} NTAU={S.SEL.NTAU} TOL={S.SEL.TOL} n=4 K=200 seed=1")
for fam, th, sig in (("ET", (1., 5.), 0.), ("ET", (1., 5.), .01), ("EP", (5., 30.), 0.), ("TE", (20.,), 0.)):
    r = R.cell(fam, th, 4, 200, sig, 1, True)
    if r["status"] != "ok":
        print("[A23] ERROR", fam, th, sig, r.get("error"))
        continue
    print(f"[A23] {fam}{th} s={sig}: t_cell={r['t_sec']:.2f}s dict={len(S.spec0(fam))}/"
          f"{len(S.spec0(fam, th, True))} true={S.true_terms(fam, th)} dir E_test={r['dir']['E_test']:.2e}")
    for vn, V in r["stlsq"].items():
        print(f"[A23]   {vn}: coarse {F(V['coarse'])} | refined {F(V['refined'])} top={V['refined']['terms'][:3]}")
