"""Error away from the singularity (protocol addendum T-ML-12L-p1, locality measurement).

For targets of T-ML-12 r9 that contain a kink |x - 0.3| or a narrow Gaussian peak centred at 0.2
(class C, 1-D; and the additive a2, a3 in their first coordinate), the final fit of mode L can record,
on the same uniform test grid as the whole-domain RMSE, the RMSE and the max error restricted to
{ |x_coord - c| > delta } for delta in DELTAS. Nothing here changes a fit: the numbers are computed
from the fitted function's predictions only. The driver enables it with --region-errors
(run_tml12.py); without the flag the final rows are byte-for-byte as before.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np

DELTAS = (0.05, 0.1, 0.2)
PRIMARY_DELTA = 0.1

# kind -> centre of the singular component, as in targets12 (_kink: 0.5|x - 0.3|; _peak: centre 0.2,
# width PEAK_W); checked against Target.sig in tests/bench/test_bench_error_away_from_feature.py.
_SING_KIND = {"kink": 0.3, "peak": 0.2}


def singularity(target) -> Optional[Tuple[int, float, str]]:
    """(coordinate, centre, kind) of the kink/peak of a T-ML-12 target, or None.
    1-D targets: coordinate 0. Additive targets a2, a3: the kink/peak sits in the first component
    (targets12: _a2[0], _a3[0]), i.e. coordinate 0."""
    for s in getattr(target, "sig", []) or []:
        if s and s[0] in _SING_KIND:
            return 0, float(s[1]), str(s[0])
    return None


def away_errors(pred: np.ndarray, y: np.ndarray, X: np.ndarray, coord: int, centre: float,
                deltas=DELTAS) -> Dict[str, Dict[str, float]]:
    """RMSE, max error and number of test points on {|X[:, coord] - centre| > delta}."""
    r = np.asarray(pred, dtype=np.float64).ravel() - np.asarray(y, dtype=np.float64).ravel()
    x = np.asarray(X, dtype=np.float64)[:, coord]
    out = {}
    for d in deltas:
        m = np.abs(x - centre) > d
        n = int(m.sum())
        if n == 0:
            out[f"{d:g}"] = {"rmse": float("nan"), "max": float("nan"), "n": 0}
        else:
            rr = r[m]
            out[f"{d:g}"] = {"rmse": float(np.sqrt(np.mean(rr * rr))), "max": float(np.max(np.abs(rr))),
                             "n": n}
    return out


def extra_for(target) -> Optional[Callable]:
    """Callable (fit, Xte, yte) -> dict merged into a final row, or None for targets without a
    kink/peak (their rows stay unchanged)."""
    sg = singularity(target)
    if sg is None:
        return None
    coord, centre, kind = sg

    def _extra(fitres, Xte, yte):
        return {"away": away_errors(fitres.predict(Xte), yte, Xte, coord, centre),
                "sing": {"coord": coord, "centre": centre, "kind": kind}}
    return _extra
