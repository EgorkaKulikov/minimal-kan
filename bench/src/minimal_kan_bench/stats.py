"""Statistics of the outcome rule (one copy).

Merged from ``experiments/paper-ml/common/gk_harness.py`` (sign_test, median_ci_sign,
min_wins_sign_test, prob_superiority, outcome) and
``minimal_kan.bench.grant_bench.stats`` (sign_test on ratios, holm, median_ci_sign).  The two
former copies computed the same quantities with different conventions; both are kept as explicit
functions and checked against the originals (tests/bench_pkg/test_stats.py):

* ``sign_test(diffs)``        -- paired differences, zeros and non-finite dropped (gk_harness);
* ``sign_test_ratios(r)``     -- ratios, ties r == 1 dropped, p = 1 for no data (grant_bench);
* ``median_ci_sign(vals)``    -- dict form (gk_harness): the narrowest symmetric order-statistics
  interval with coverage >= level; non-finite values dropped; if n is too small, the whole range
  with a note.  ``median_ci_sign_tuple`` is the grant_bench form (tuple, None if n is too small,
  no filtering).  On finite data with enough points they give the same median and interval.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["sign_test", "sign_test_ratios", "median_ci_sign", "median_ci_sign_tuple",
           "min_wins_sign_test", "prob_superiority", "outcome", "holm", "VERDICTS"]

VERDICTS = ("win", "loss", "equivalence", "difference not established")


def _binom_two_sided(k: int, n: int) -> float:
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def sign_test(diffs: Sequence[float]) -> Dict[str, float]:
    """Two-sided sign test on paired values (zeros and non-finite dropped)."""
    v = [float(t) for t in diffs if t != 0 and math.isfinite(t)]
    n = len(v)
    pos = sum(1 for t in v if t > 0)
    if n == 0:
        return {"pos": 0, "n": 0, "p": float("nan")}
    return {"pos": pos, "n": n, "p": _binom_two_sided(min(pos, n - pos), n)}


def sign_test_ratios(r: Sequence[float]) -> Tuple[int, int, float]:
    """Two-sided sign test of log r = 0; ties (r == 1) dropped.  Returns (n+, n-, p)."""
    pos = sum(1 for v in r if v > 1)
    neg = sum(1 for v in r if v < 1)
    n = pos + neg
    if n == 0:
        return 0, 0, 1.0
    p = 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n
    return pos, neg, min(1.0, p)


def median_ci_sign(vals: Sequence[float], level: float = 0.95) -> Dict[str, float]:
    """Median and distribution-free CI by order statistics (sign method)."""
    v = sorted(float(t) for t in vals if math.isfinite(t))
    n = len(v)
    if n == 0:
        return {"median": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0,
                "coverage": float("nan")}
    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    best = None
    for j in range(0, n // 2):
        cov = 1.0 - 2.0 * sum(math.comb(n, i) for i in range(j + 1)) / 2.0 ** n
        if cov >= level:
            best = (j, cov)
    if best is None:
        return {"median": med, "lo": v[0], "hi": v[-1], "n": n,
                "coverage": 1.0 - 2.0 / 2.0 ** n, "note": "n too small for level"}
    j, cov = best
    return {"median": med, "lo": v[j], "hi": v[n - 1 - j], "n": n, "coverage": cov}


def median_ci_sign_tuple(r: Sequence[float], conf: float = 0.95
                         ) -> Optional[Tuple[float, float, float]]:
    """(median, lo, hi) with coverage >= conf (grant_bench form); None if n is too small."""
    x = sorted(r)
    n = len(x)
    if n == 0:
        return None
    med = (x[(n - 1) // 2] + x[n // 2]) / 2
    for j in range(n // 2, -1, -1):
        cov = 1 - 2 * sum(math.comb(n, i) for i in range(j + 1)) / 2 ** n
        if cov >= conf:
            return med, x[j], x[n - 1 - j]
    return None


def min_wins_sign_test(n: int, alpha: float = 0.05) -> Optional[int]:
    """Smallest number of wins out of n non-tied cells with two-sided p < alpha (None: impossible).

    n = 12 needs 10 wins, n = 6 needs 6, n <= 5 cannot reach p < 0.05.  Choose the number of
    cells of a protocol from this before the run.
    """
    for k in range(n // 2 + 1, n + 1):
        if sign_test([1.0] * k + [-1.0] * (n - k))["p"] < alpha:
            return k
    return None


def prob_superiority(ratios: Sequence[float]) -> float:
    """Share of cells with r = E_rival / E_ours > 1 (ties count 1/2): estimate of P(ours better)."""
    v = [float(r) for r in ratios if math.isfinite(r) and r > 0]
    if not v:
        return float("nan")
    return (sum(1.0 for r in v if r > 1) + 0.5 * sum(1.0 for r in v if r == 1)) / len(v)


def outcome(ratios: Sequence[float], band: Tuple[float, float] = (0.8, 1.25),
            alpha: float = 0.05) -> Dict[str, object]:
    """Outcome rule: r = E_rival / E_ours per cell (cell = median over seeds).

    win / loss if the sign test of log r has p < alpha, else equivalence if the median CI lies in
    ``band``, else "difference not established".  Reported with the power
    (``min_wins_sign_test``) and ``prob_superiority``.
    """
    st = sign_test([math.log(r) for r in ratios if r > 0])
    ci = median_ci_sign(ratios)
    if st["n"] and st["p"] < alpha:
        verdict = "win" if st["pos"] > st["n"] - st["pos"] else "loss"
    elif ci["n"] and band[0] <= ci["lo"] and ci["hi"] <= band[1]:
        verdict = "equivalence"
    else:
        verdict = "difference not established"
    return {"verdict": verdict, "sign": st, "median_ci": ci,
            "min_wins": min_wins_sign_test(st["n"], alpha) if st["n"] else None,
            "prob_superiority": prob_superiority(ratios)}


def holm(pvals: List[float], alpha: float = 0.05) -> List[bool]:
    """Holm step-down: which hypotheses are rejected at family-wise level alpha."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    rej = [False] * len(pvals)
    m = len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej
