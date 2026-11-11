"""One ES2 cell (former experiments/kan2/scripts/run_es2.cell): recovery of the analytic form.

Design (A-20/A-21/A-22/A-23 as in the stored rerun): targets TH, intervals AB, K points, noise SIG,
seeds 1..5, n in {4, 8, 16}; STLSQ (grid + oracle dictionaries) only at the first n (=4) because it
does not depend on n.
"""
from __future__ import annotations

import math
import time

from minimal_kan.basis import grid as grids

from . import _core as E
from ...common import stlsq as S

TH = {"ET": [(.5, 3.), (1., 5.), (.25, 8.)], "EP": [(2., 7.), (5., 30.)], "TE": [(3.,), (20.,)]}
AB = {"ET": (0., 4.), "EP": (0., 1.), "TE": (0., 1.)}
KS, SIG, NS = [50, 200, 1000], [0., .01, .02, .05], [4, 8, 16]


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
        if with_stlsq:
            rec["stlsq"] = S.stlsq_cell(Tg, parts)
        rec["status"] = "ok"
    except Exception as ex:
        rec.update(status="error", error=f"{type(ex).__name__}: {ex}")
    rec["t_sec"] = time.perf_counter() - t0
    return rec


def combos():
    """(fam, th, n, K, sigma) of the stored design (7 targets x 3 n x 3 K x 4 sigma = 252 cells x 5 seeds)."""
    for fam in ("EP", "ET", "TE"):
        for th in TH[fam]:
            for n in NS:
                for K in KS:
                    for s in SIG:
                        yield fam, tuple(th), n, K, s
