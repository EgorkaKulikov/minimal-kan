"""Sign test, Holm correction, median CI by order statistics (README rule of outcomes)."""
from __future__ import annotations

from math import comb
from typing import List, Optional, Tuple


def sign_test(r: List[float]) -> Tuple[int, int, float]:
    """Two-sided sign test of log r = 0; ties (r == 1) dropped. Returns (n+, n-, p)."""
    pos = sum(1 for v in r if v > 1)
    neg = sum(1 for v in r if v < 1)
    n = pos + neg
    if n == 0:
        return 0, 0, 1.0
    k = min(pos, neg)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return pos, neg, min(1.0, p)


def holm(pvals: List[float], alpha: float = 0.05) -> List[bool]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    rej = [False] * len(pvals)
    m = len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def median_ci_sign(r: List[float], conf: float = 0.95) -> Optional[Tuple[float, float, float]]:
    """(median, lo, hi): distribution-free CI with coverage >= conf; None if k too small."""
    x = sorted(r)
    n = len(x)
    if n == 0:
        return None
    med = (x[(n - 1) // 2] + x[n // 2]) / 2
    best = None
    for j in range(n // 2, -1, -1):  # interval [x_j, x_{n-1-j}]
        cov = 1 - 2 * sum(comb(n, i) for i in range(j + 1)) / 2 ** n
        if cov >= conf:
            best = (med, x[j], x[n - 1 - j])
            break
    return best
