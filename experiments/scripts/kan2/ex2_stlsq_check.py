# -*- coding: utf-8 -*-
"""EX2 item 4 feasibility (plan -EX-p4.md): STLSQ-oracle (es2_stlsq, A-22/23) on ET(1,5), [0,4] applied to the true
function (no noise) and to sigma=0.01 noisy values (ec1_dense.noisy; fit seed 1, validation seed 101); strict cls_ok
and relaxed cls_ok_rel (ex2_interp). -> raw/probe/EX2-stlsq-check.txt"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import sys, time
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import ec1_common as G, ec1_dense as D, ex1_rbfw as X, ex2_common as X2, ex2_interp as XI   # noqa: E401,E402
OUT = _P.RAW / "probe/EX2-stlsq-check.txt"
L = ["# EX2 STLSQ-oracle check on ET(1,5) [0,4] (es2_stlsq.stlsq_variant, oracle=True, refined stage)"]
T = G.target("ET:1,5")
tf, tt = G.grids_for(T)
S_ = dict(T=T, tf=tf, tv=X.val_grid(T), tt=tt)
for nm, yf, yv in (("exact", T["f"](tf), T["f"](S_["tv"])),
                   ("sigma=0.01", D.noisy(T["f"](tf), 1), D.noisy(T["f"](S_["tv"]), 101))):
    t0 = time.time()
    r = X2.interp(S_, np.asarray(yf, float), np.asarray(yv, float))
    L.append(f"{nm}: cls_ok={r['cls_ok']} cls_ok_rel={XI.relax(S_, r)} e_theta={r['e_theta']} n_terms={r['n_terms']} "
             f"val_err={r['val_err']:.2e} t={time.time() - t0:.1f}s terms={[q[:3] + ['%.1e' % q[3]] for q in r['terms'][:5]]}")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
