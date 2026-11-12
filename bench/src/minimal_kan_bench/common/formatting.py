"""Number formatting and sign-test helpers shared by the suites (AR-5 / CL-5).

The bench core has the single m·10^e formatter ``minimal_kan_bench.tables.sci`` (mantissa from Python's ``e``
format, always in [1, 10)); suites whose published tables match it call it directly.  Three published suites
(approx_e md / tables, training_e e8) used a *different* rule -- exponent ``floor(log10|x|)`` and mantissa
``x / 10^e``, which prints ``10.00·10^{-5}`` for 9.996e-5 -- and their stored tables must stay byte-identical,
so that rule is kept here, once, as ``sci_floor`` (LEGACY, published tables only; new tables use
``tables.sci``).

``binom_two_sided(k, n)`` is the exact two-sided sign-test p of k successes out of n (n = 0 -> 1.0); it is
``minimal_kan_bench.stats.sign_test_ratios`` (empty_p = 1.0) on counts, so suites holding counts need no copy.
"""
from __future__ import annotations

import math
from typing import Any, Optional

from ..stats import sign_test_ratios

__all__ = ["sci_floor", "binom_two_sided", "binom_upper"]


def sci_floor(x: Any, digits: int = 2, *, space: bool = False, zero: str = "0",
              missing: str = "---") -> str:
    """LEGACY m·10^e of the published approx_e / training_e tables: e = floor(log10|x|), m = x / 10^e.

    None / nan -> ``missing``; 0 -> ``zero``.  Kept only for byte-identical published tables."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return missing
    if x == 0:
        return zero
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f"${m:.{digits}f}\\cdot{' ' if space else ''}10^{{{e}}}$"


def binom_two_sided(k: int, n: int, empty: Optional[float] = 1.0) -> float:
    """Exact two-sided sign-test p for k successes out of n (p = 1/2); n = 0 -> ``empty``."""
    if n == 0:
        return empty
    return sign_test_ratios([2.0] * int(k) + [0.5] * (int(n) - int(k)))[2]


def binom_upper(w: int, n: int) -> float:
    """One-sided sign-test p: P(X >= w), X ~ Bin(n, 1/2) (the paired 'ours better' tests of the kan2 / EC3
    summaries).  The caller decides what n = 0 or a small n means."""
    return sum(math.comb(n, i) for i in range(w, n + 1)) / 2 ** n
