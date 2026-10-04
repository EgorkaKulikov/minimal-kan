# -*- coding: utf-8 -*-
"""Synthetic check of the EX2 E column (ex_sum_lib.e_col): A-4 on lower medians + one-sided sign test over paired seeds.
Cases outside hypothesis cells; output raw/probe/EX2-synth-sign.txt; exit 1 on any mismatch."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_P.SRC))
import ex_sum_lib as SL                                    # noqa: E402
import ex1_cells as XC                                    # noqa: E402  A-47 n1


def rs(a, b):
    return ([dict(variant="s", seed=i, E=e) for i, e in enumerate(a)] +
            [dict(variant="x", seed=i, E=e) for i, e in enumerate(b)])


CASES = [("1 seed, ratio 400 (as EX-summary-probe L15)", [5.9e-5], [2.4e-2], SL.UNS),
         ("1 seed, mirror (LOSS by medians)", [2.4e-2], [5.9e-5], SL.UNS),
         ("5 seeds, all s<x", [1.] * 5, [400.] * 5, "WIN"),
         ("5 seeds, 2 ties (3 untied)", [1.] * 5, [1., 1., 3., 3., 3.], SL.UNS),
         ("10 seeds, 6 s<x, 4 s>x, medians 1 vs 5", [1.] * 6 + [10.] * 4, [5.] * 10, "PARITY (sign p=0.377)"),
         ("10 seeds, medians within 2x", [1.] * 10, [1.5] * 10, "PARITY")]
L, bad = ["# EX2 E column + EX1 theta_n sign paired by data seed (A-47 n1), synthetic (sign untestable -> '%s', not PARITY)" % SL.UNS], 0
for nm, a, b, exp in CASES:
    o = SL.e_col(rs(a, b), "s", "x")
    bad += o != exp
    L.append("%s: %s (expected %s) %s" % (nm, o, exp, "ok" if o == exp else "FAIL"))
N1 = (("n1: theta_n [6,9,12,16,16] vs RBF-w_n [9,12,16,27,27]", [6, 9, 12, 16, 16], [9, 12, 16, 27, 27], (5, 0, 1 / 32)),
      ("n1: theta_n [12,12,12,16,16] vs RBF-w_n [16,16,16,12,12]", [12, 12, 12, 16, 16], [16, 16, 16, 12, 12], (3, 2, .5)),
      ("n1: RBF-w_n unreached on 4 seeds", [27, 48, 48, 64, 64], [64, None, None, None, None], (5, 0, 1 / 32)))
for nm, ps, px, exp in N1:
    o = XC.sign_cell(dict(per_seed=ps), dict(per_seed=px)); g = (o["wins"], o["losses"], o["p"])
    bad += g != exp
    L.append("%s: paired (wins, losses, p) %s (expected %s); vs RBF-w median: p %s %s" % (
        nm, g, exp, XC.sign_p(ps, SL.med(px))["p"], "ok" if g == exp else "FAIL"))
try:
    XC.sign_cell(dict(per_seed=[1] * 5), dict(N_tol=16)); ok1 = False
except AssertionError:
    ok1 = True
bad += not ok1
L.append("n1: cell without RBF-w per seed -> AssertionError: %s" % ("ok" if ok1 else "FAIL"))
L.append("result: %s" % ("PASS" if not bad else "FAIL %d" % bad))
out = _P.RAW / "probe/EX2-synth-sign.txt"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
sys.exit(1 if bad else 0)
