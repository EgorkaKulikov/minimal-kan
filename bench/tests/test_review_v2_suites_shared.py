"""AR-5 / CL-5 / CL-6: suites use the core statistics, one formatter per rule and one JSON helper."""
import json
import re
from pathlib import Path

import numpy as np

import minimal_kan_bench
from minimal_kan_bench.common.formatting import binom_two_sided, sci_floor
from minimal_kan_bench.common.jsonio import jsonable
from minimal_kan_bench.stats import sign_test_ratios
from minimal_kan_bench.tables import sci

PKG = Path(minimal_kan_bench.__file__).resolve().parent
SUITES = PKG / "suites"


def _src():
    for f in list(SUITES.rglob("*.py")) + list((PKG / "common").rglob("*.py")):
        yield f, f.read_text(encoding="utf-8")


def test_no_json_roundtrip_or_handwritten_jsonl_reader_in_suites():
    bad = [str(f.relative_to(PKG)) for f, s in _src()
           if f.name != "jsonio.py"
           and (re.search(r"json\.loads\(json\.dumps", s)
                or (f.relative_to(PKG).as_posix() != "common/jsonl.py"
                    and re.search(r"json\.loads\((l|ln|line)\)", s)))]
    assert not bad, bad


def test_no_local_mantissa_formatter_or_binomial_copy():
    pat = re.compile(r"math\.floor\(math\.log10|math\.comb\(")
    allowed = {"formatting.py", "_stats.py", "_t12c_stats.py", "_e14_stats.py", "tml6.py"}
    bad = []
    for f, s in _src():
        for i, line in enumerate(s.splitlines(), 1):
            if pat.search(line) and f.name not in allowed:
                bad.append(f"{f.relative_to(PKG)}:{i}")
    assert not bad, bad


def test_binom_matches_suite_conventions():
    from minimal_kan_bench.suites.continual_e._stats import sign_test_p as c13
    from minimal_kan_bench.suites.forecasting_e._stats import sign_test_p as f11
    from minimal_kan_bench.suites.synthetic_tml.tml6 import binom_two_sided as t6
    from minimal_kan_bench.suites.timing_e._t12c_stats import binom_two_sided as t12
    for n in range(0, 25):
        for k in range(n + 1):
            p = binom_two_sided(k, n)
            assert t6(k, n) == p and t12(k, n) == p and c13(k, n - k) == p
    assert binom_two_sided(0, 0) == 1.0
    r = [2.0, 0.5, 1.0, 3.0, 3.0]
    pos, neg, p = sign_test_ratios(r)
    assert f11(r) == (p, pos, neg)


def test_formatters():
    assert sci(9.996e-5) == "$1.00\\cdot10^{-4}$"
    assert sci_floor(9.996e-5) == "$10.00\\cdot10^{-5}$"       # LEGACY rule of published tables, kept
    assert sci_floor(0.0) == "0" and sci_floor(None) == "---"
    from minimal_kan_bench.suites.approx_e import st_tables
    from minimal_kan_bench.suites.layers_e import tables as lt
    assert lt.sci(1.234e-7) == sci(1.234e-7)
    assert st_tables.tex_num(1.234e-7) == "$1.23\\cdot 10^{-7}$"


def test_jsonable_is_the_former_roundtrip():
    obj = {"a": (1, np.float64(2.5)), 3: [np.float32(1.5)]}
    assert jsonable(obj) == json.loads(json.dumps(obj, default=float))
    assert jsonable({"p": (1, 2)}, default=None) == {"p": [1, 2]}
