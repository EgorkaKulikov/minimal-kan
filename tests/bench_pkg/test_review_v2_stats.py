"""Review v2 fixes of the statistics and table core: exact fits (BG-05), unknown rival (BG-06), one
m·10^e formatter and n = 0 -> nan (AR-5 / CL-5)."""
import math

import pytest

from minimal_kan_bench import stats as S
from minimal_kan_bench.analysis import analyse_records
from minimal_kan_bench.tables import sci


def test_rival_exact_fits_are_a_loss():
    o = S.outcome([0.0] * 10 + [2.0])
    assert o["verdict"] == "loss" and o["sign"]["n"] == 11
    assert o["prob_superiority"] == pytest.approx(1 / 11)


def test_own_exact_fits_are_a_win():
    o = S.outcome([math.inf] * 9 + [2.0])
    assert o["verdict"] == "win" and o["prob_superiority"] == 1.0


def _recs(rows):
    return [{"status": "ok", "method": m, "target": t, "factors": {}, "metrics": {"e": v}}
            for m, t, v in rows]


def test_analysis_keeps_zero_error_cells():
    rows = [("T", f"c{i}", 0.0) for i in range(6)] + [("B", f"c{i}", 1.0) for i in range(6)]
    c = analyse_records(_recs(rows), {"metric": "e", "ours": "T"})["comparisons"]["B"]
    assert c["missing"] == [] and len(c["cells"]) == 6 and c["verdict"] == "win"
    both = analyse_records(_recs([("T", "a", 0.0), ("B", "a", 0.0)]), {"metric": "e", "ours": "T"})
    assert both["comparisons"]["B"]["ratios"] == [1.0]


def test_unknown_rival_is_an_error():
    rows = [("T", "a", 1.0), ("B", "a", 2.0)]
    with pytest.raises(ValueError, match="BB"):
        analyse_records(_recs(rows), {"metric": "e", "ours": "T", "rivals": ["BB"]})


def test_no_data_gives_nan_everywhere():
    assert math.isnan(S.sign_test([])["p"])
    nan = float("nan")
    assert math.isnan(S.sign_test_ratios([], empty_p=nan)[2])
    assert math.isnan(S.sign_test_ratios([1.0, 1.0], empty_p=nan)[2])
    assert S.sign_test_ratios([]) == (0, 0, 1.0)      # former grant_bench default, golden-pinned
    assert math.isnan(S.prob_superiority([]))


@pytest.mark.parametrize("x, kw, out", [
    (9.996e-5, {}, r"$1.00\cdot10^{-4}$"),
    (1.234e-7, {}, r"$1.23\cdot10^{-7}$"),
    (-2.5e3, {"digits": 1}, r"$-2.5\cdot10^{3}$"),
    (1e-4, {"space": True}, r"$1.00\cdot 10^{-4}$"),
    (1e-4, {"math_mode": False}, r"1.00\cdot10^{-4}"),
    (None, {}, "---"),
    (float("nan"), {}, "---"),
    (float("inf"), {"missing": "--"}, "--"),
    (0.0, {}, r"$0.00\cdot10^{0}$"),
    (0.0, {"zero": "0"}, "0"),
])
def test_sci_formatter(x, kw, out):
    assert sci(x, **kw) == out
