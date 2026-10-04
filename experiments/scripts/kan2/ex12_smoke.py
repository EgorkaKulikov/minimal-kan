# -*- coding: utf-8 -*-
"""EX1 branch smoke (plan -EX-p8; outside hypothesis cells: es3c, synthetic summaries): sign test, censoring,
validation-grid assert, dense n with c re-selected, both_fu / ill_cond_rule / sign branches of ex1_cells.cells."""
import sys
from pathlib import Path
S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import ec1_common as G, ec1_dense as D, ec1_util as U, ex1_rbfw as X, ex1_cells as XC   # noqa: E401,E402
L = []


def ok(name, cond, info=""):
    L.append(f"{'OK  ' if cond else 'FAIL'} {name} {info}")


s = XC.sign_p([6, 9, 12, 16, 16], 27)
ok("EX1 sign 5/5 -> p=1/32", s["p"] == 1 / 32, s)
ok("EX1 sign ties -> untestable", not XC.sign_p([16, 16, 16, 16, 12], 16)["testable"])
ok("EX1 censor WIN/A-4/n.c.", (U.censor(9, 27), U.censor(16, 27), U.censor(None, None)) == ("WIN", "A-4", "not_comparable"))
T = G.target("es3c")
tf, tt = G.grids_for(T)
tv = X.val_grid(T)
try:
    X.check_grids(tf, tf, tt)
    ok("EX1 validation-grid assert fires", False)
except AssertionError:
    ok("EX1 validation-grid assert fires", True)
rs = [X.record(T, M, tf, tv, tt, True) for M in range(5, 10)]
ok("EX1 dense records (N, c*, E, ill)", all(r["n"] == r["N"] - 1 for r in rs),
   [(r["N"], r["c"], "%.1e" % r["E"], r["ill_cond"]) for r in rs])
n = D.dense(lambda M: X.record(T, M, tf, tv, tt, True), "E", 1e-6, G.LEVELS, 9)
ok("EX1 dense N_tol(1e-6) from scan 9", n is not None and n <= 9, n)
a = lambda N, Ns, fu, ill, ps=None: dict(N_tol=N, N_tol_strict=Ns, forced_unreached=fu, ill_cond=ill,  # noqa: E731
                                         **({"per_seed": ps} if ps else {}))
P1 = {("es3c", "spec_hat_n"): dict(records=[], summary={"E@0.01": a(12, 12, True, False, [9, 9, 12, 12, 16]),
                                                         "E@0.0001": a(12, None, False, True, [9, 9, 12, 12, 16])})}
Sx = {"E@0.01": a(30, 30, True, False), "E@0.0001": a(30, 30, False, False)}
c = {e["metric"]: e for e in XC.cells("es3c", T, tf, tv, tt, Sx, P1)}
ok("EX1 cells both_fu", c["E@0.01"]["excl"] == "both_fu")
ok("EX1 cells ill_cond_rule", c["E@0.0001"]["excl"] == "ill_cond_rule")
ok("EX1 cells sign 5/5", c["E@0.01"]["sign"]["wins"] == 5, c["E@0.01"]["sign"])
ok("EX1 RBF-w alone FU does not exclude", XC.cells("es3c", T, tf, tv, tt, {"E@0.01": a(30, 30, True, False)},
   {("es3c", "spec+0.05"): dict(records=[], summary={"E@0.01": a(12, 12, False, False)})})[0]["excl"] is None)
print("\n".join(L))
