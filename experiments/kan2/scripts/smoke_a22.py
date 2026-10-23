"""A-22 smoke: STLSQ with validated threshold (output: raw/ES24-A22-smoke.txt).

ET(1,5) sigma=0 and 0.01, EP(5,30) sigma=0; K=200, seed 1; full ES2 cell n=4 (+STLSQ).
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es2_stlsq as S                                  # noqa: E402
import run_es2 as R                                    # noqa: E402

print(f"== A-22 smoke: NTAU={S.SEL.NTAU} TLO={S.SEL.TLO} TOL={S.SEL.TOL} ITER={S.SEL.ITER}")
for fam, th, sig in (("ET", (1., 5.), 0.), ("ET", (1., 5.), .01), ("EP", (5., 30.), 0.)):
    t0 = time.perf_counter()
    r = R.cell(fam, th, 4, 200, sig, 1, True)
    dt = time.perf_counter() - t0
    if r["status"] != "ok":
        print("[A22] ERROR", fam, th, sig, r.get("error"))
        continue
    for st, m in r["stlsq"].items():
        print(f"[A22] STLSQ {fam}{th} K=200 K_fit={m['k_fit']} s={sig} {st}: terms={m['n_terms']}"
              f" tau_sel={m['tau_sel']:.3e} tau_rel={m['tau_rel']:.1e} n_tau_ok={m['n_tau_ok']}"
              f" sweeps={m['sweeps']} cls_ok={m['cls_ok']} und_before_cap="
              f"{m['underdetermined_before_cap']} val={m['val_err']:.2e} E_test={m['E_test']:.2e}"
              f" top={m['terms'][:3]}")
        print(f"[A22]   path [tau_rel, terms, val]: "
              f"{[[f'{a:.0e}', b, f'{c:.1e}'] for a, b, c in m['tau_path']]}")
    print(f"[A22] cell n=4+STLSQ t={dt:.2f}s (spline s2b E_test={r['s2b']['E_test']:.2e})")
