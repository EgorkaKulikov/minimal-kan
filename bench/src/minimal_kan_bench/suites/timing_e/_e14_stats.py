"""Summary statistics of the training-time study (former ``run_e14_timing.py`` ``summarize``, ``sign_test`` and
``common_e347.median_iqr``), copied verbatim in their arithmetic so that the stored summaries are reproduced
exactly from the stored replicate times."""
from __future__ import annotations

import math
import statistics
from typing import Dict, Sequence, Tuple


def median_iqr(xs: Sequence[float]) -> Tuple[float, float]:
    """Median and interquartile range (medians of the lower and upper halves)."""
    v = sorted(float(x) for x in xs)
    if len(v) == 1:
        return v[0], 0.0
    med = statistics.median(v)
    mid = len(v) // 2
    lo = statistics.median(v[:mid])
    hi = statistics.median(v[mid + (len(v) % 2):]) if len(v) > 1 else med
    return med, hi - lo


def summarize(vals: Sequence[float]) -> Dict[str, float]:
    """Median, IQR, mean, SD, standard error of the mean, min, max, count."""
    v = [float(t) for t in vals]
    med, iqr = median_iqr(v)
    sd = statistics.stdev(v) if len(v) > 1 else float("nan")
    return dict(median=med, iqr=iqr, mean=statistics.fmean(v), sd=sd,
                se=sd / math.sqrt(len(v)) if len(v) > 1 else float("nan"),
                lo=min(v), hi=max(v), n=len(v))


def sign_test(vals: Sequence[float]) -> Dict[str, float]:
    """Sign test: number of positive values and the two-sided p (exact binomial, p = 1/2)."""
    v = [float(t) for t in vals]
    n = len(v)
    pos = sum(1 for t in v if t > 0)
    obs = abs(pos - n / 2)
    p = sum(math.comb(n, i) for i in range(n + 1)
            if abs(i - n / 2) >= obs - 1e-12) / 2.0 ** n
    return dict(pos=pos, n=n, p=p)


def m1_summary(raw, families: Sequence[str]) -> Dict[str, object]:
    """Per-cell summaries of M1 from the replicate times ``raw`` ([{family: s per epoch}]): t, eta (vs B),
    vs_ctrl (eta_G - eta_ctrl in the same replicate) and the sign test of vs_ctrl (former ``m1``)."""
    eta_of = {f: [(p[f] - p["B"]) / p["B"] for p in raw] for f in families}
    t = {f: summarize([p[f] for p in raw]) for f in families}
    eta = {f: summarize(eta_of[f]) for f in families if f != "B"}
    rivals = [f for f in families if f not in ("B", "B_ctrl")]
    diff = {f: [a - c for a, c in zip(eta_of[f], eta_of["B_ctrl"])] for f in rivals}
    return {"t": t, "eta": eta, "vs_ctrl": {f: summarize(diff[f]) for f in rivals},
            "sign": {f: sign_test(diff[f]) for f in rivals}}
