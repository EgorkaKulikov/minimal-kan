"""Statistics of the continual-learning suite (former t13stats.py, verbatim).

T-ML-13 statistics (protocol p3 + p2 by reference). Pure functions, no I/O.

Outcome rule (protocol README of the author's working protocols, not published): two-sided sign test over cells (cell value = median over seeds);
r = E_competitor / E_ours = 10**Delta, Delta = ACC_log(comp) - ACC_log(ms-naive) (> 0 favours us).
Equivalence: median r and its >= 95 % order-statistic CI inside [0.8, 1.25]; otherwise
'not established'. Ties |Delta| < 1e-12 -> sign 0, excluded from the sign test (p3 minor 1).
n < 10 cells in the criterion -> 'not testable' (p3 minor 2).
"""
from __future__ import annotations

from ...common.formatting import binom_two_sided as _binom_core

import math
from typing import Dict, List, Optional, Sequence, Tuple

ALPHA = 0.05
TIE = 1e-12
BAND = (0.8, 1.25)
MIN_N = 10


def binom_cdf_half(k: int, n: int) -> float:
    """P(X <= k), X ~ Bin(n, 1/2)."""
    if k < 0:
        return 0.0
    return sum(math.comb(n, i) for i in range(0, min(k, n) + 1)) / 2.0 ** n


def sign_test_p(k_pos: int, k_neg: int) -> float:
    """Two-sided exact sign test p-value (core stats via common.formatting.binom_two_sided)."""
    return _binom_core(k_pos, k_pos + k_neg)


def signs(deltas: Sequence[float]) -> Tuple[int, int, int]:
    """(k_pos, k_neg, n_ties)."""
    kp = sum(1 for d in deltas if d > TIE)
    kn = sum(1 for d in deltas if d < -TIE)
    return kp, kn, len(deltas) - kp - kn


def holm(pvals: Sequence[float], alpha: float = ALPHA) -> Tuple[List[bool], List[float]]:
    """Holm step-down. Returns (reject flags, adjusted p) in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    rej = [False] * m
    adj = [1.0] * m
    running, stop = 0.0, False
    for j, i in enumerate(order):
        running = max(running, min(1.0, (m - j) * pvals[i]))
        adj[i] = running
        if not stop and pvals[i] <= alpha / (m - j):
            rej[i] = True
        else:
            stop = True
    return rej, adj


def min_concordant(n: int, level: float) -> Optional[int]:
    """Smallest k with sign_test_p(k, n - k) <= level (None if impossible)."""
    for k in range((n + 1) // 2, n + 1):
        if sign_test_p(k, n - k) <= level:
            return k
    return None


def holm_thresholds(n: int, m: int, alpha: float = ALPHA) -> List[Optional[int]]:
    return [min_concordant(n, alpha / (m - j)) for j in range(m)]


def median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def median_ci(xs: Sequence[float], cover: float = 0.95) -> Optional[Tuple[float, float, float]]:
    """Order-statistic (sign-method) CI for the median with coverage >= cover.
    Returns (lo, hi, coverage) for the narrowest such interval, or None if none exists."""
    s = sorted(xs)
    n = len(s)
    best = None
    for k in range(1, n // 2 + 1):
        cov = 1.0 - 2.0 * binom_cdf_half(k - 1, n)
        if cov >= cover:
            best = (s[k - 1], s[n - k], cov)
        else:
            break
    return best


def decide(deltas: Sequence[float], rejected: Optional[bool] = None,
           alpha: float = ALPHA) -> Dict:
    """Outcome of one comparison over cells. `rejected` = Holm decision if the family is adjusted,
    else the plain test at alpha is used. deltas: per-cell Delta (verification cells removed)."""
    kp, kn, nt = signs(deltas)
    n = kp + kn
    p = sign_test_p(kp, kn)
    out = {"k_pos": kp, "k_neg": kn, "n_ties": nt, "n": n, "p": p}
    if n < MIN_N:
        out["outcome"] = "not_testable"
        return out
    rej = (p <= alpha) if rejected is None else rejected
    rs = [10.0 ** d for d in deltas]
    med = median(rs)
    ci = median_ci(rs)
    out.update({"median_r": med, "ci": list(ci) if ci else None})
    if rej and kp > kn:
        out["outcome"] = "win"
    elif rej and kn > kp:
        out["outcome"] = "loss"
    elif ci is not None and BAND[0] <= ci[0] and ci[1] <= BAND[1] and BAND[0] <= med <= BAND[1]:
        out["outcome"] = "equivalence"
    else:
        out["outcome"] = "not_established"
    return out
