"""P_eps, ratios and censoring of protocol T-ML-12 r9 (T-ML-12c-p9, findings M3, M4, m4).

A curve is a list of nodes (P, E) in increasing P, where E is the test RMSE of one final seed at
that node, or None when the node does not count (failed fit, cond2 above the declared limit, or
not computed). ``complete`` tells whether the curve reaches P_max of the declared grid (False when
the sweep stopped early by the declared stop rule).

P_eps (M4): the smallest node P_i such that E <= eps at node i and at the two following nodes;
near the end of a complete grid it suffices that E <= eps at every remaining node. An early dip
below eps that does not hold is not counted. The value is interpolated linearly in
(log P, log E) between the node before the first holding node and that node; the bracket
(P_low, P_high) = (P_{i-1}, P_i) is kept for the conservative ratio. No holding node -> censored.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

HOLD = 3          # the node and the two following nodes


@dataclass
class PEps:
    value: float          # interpolated P_eps; math.inf if censored
    p_low: float          # left node of the interpolation bracket (= value if first node holds)
    p_high: float         # right node (first holding node); math.inf if censored
    censored: bool
    at_first_node: bool = False


def _ok(E: Optional[float], eps: float) -> bool:
    return E is not None and math.isfinite(E) and E <= eps


def p_eps(curve: Sequence[Tuple[float, Optional[float]]], eps: float,
          complete: bool = True) -> PEps:
    n = len(curve)
    for i in range(n):
        tail = curve[i:i + HOLD]
        if len(tail) < HOLD and not complete:
            break                      # following nodes were not computed: unknown, not holding
        if all(_ok(E, eps) for _, E in tail):
            Pi, Ei = curve[i]
            if i == 0:
                return PEps(float(Pi), float(Pi), float(Pi), False, True)
            Pp, Ep = curve[i - 1]
            if Ep is None or not math.isfinite(Ep) or Ep <= 0 or Ei <= 0:
                val = float(Pi)
            else:
                lp0, lp1 = math.log(Pp), math.log(Pi)
                le0, le1 = math.log(Ep), math.log(Ei)
                val = math.exp(lp0 + (math.log(eps) - le0) * (lp1 - lp0) / (le1 - le0)) \
                    if le1 != le0 else float(Pi)
                val = min(max(val, float(Pp)), float(Pi))
            return PEps(val, float(Pp), float(Pi), False)
    return PEps(math.inf, math.inf, math.inf, True)


def median(xs: Sequence[float]) -> float:
    """Median with +inf allowed (censored values)."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return math.nan
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def median_ci_lower(xs: Sequence[float], level: float = 0.95) -> float:
    """Distribution-free lower bound of the two-sided level-CI of the median (order statistic)."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return math.nan
    alpha = 1.0 - level
    # largest k with P(Bin(n, 1/2) <= k - 1) <= alpha / 2  -> lower bound s[k-1] (1-based k)
    cdf, k = 0.0, 0
    for j in range(n + 1):
        cdf += math.comb(n, j) / 2 ** n
        if cdf > alpha / 2:
            k = j
            break
    return s[max(k - 1, 0)] if k >= 1 else s[0]


@dataclass
class Ratio:
    rho: float            # median P_eps(base) / median P_eps(phi_hat); inf/0 by the M3 table
    sign: int             # +1 for phi_hat, -1 against, 0 excluded (both censored)
    k_cons: float         # conservative k (lower CI bound of median P_low(base)/P_high(phi)), floored to 0.1
    note: str


def ratio(phi: List[PEps], base: List[PEps], p_max: float) -> Ratio:
    """Cell ratio by the censoring table of T-ML-12c-p9 (medians over final seeds)."""
    mp = median([x.value for x in phi])
    mb = median([x.value for x in base])
    pc, bc = math.isinf(mp), math.isinf(mb)
    if pc and bc:
        return Ratio(math.nan, 0, math.nan, "both censored: excluded")
    if pc:
        return Ratio(0.0, -1, 0.0, "phi_hat censored, base reached: against phi_hat, rho=0")
    if bc:
        return Ratio(p_max / mp, +1, math.floor(10 * p_max / mp) / 10,
                     "base censored: rho >= P_max / P_eps(phi_hat)")
    ks = [(b.p_low if not b.censored else p_max) / (p.p_high if not p.censored else math.inf)
          for p, b in zip(phi, base)]
    k = median_ci_lower(ks)
    rho = mb / mp
    return Ratio(rho, +1 if rho > 1 else (-1 if rho < 1 else 0),
                 math.floor(10 * k) / 10 if math.isfinite(k) else k, "")
