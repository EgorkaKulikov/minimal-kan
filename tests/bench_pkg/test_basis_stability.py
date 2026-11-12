"""Migration of E15 to the bench (experiments/basis-stability, suite approx_e, task basis-stability).

* the config is valid and resolves by its alias; the plan equals the stored rows;
* ``mkbench analyse`` on the stored rows reproduces both former raw files exactly (rtol 0, pure re-assembly) and
  the four published tables byte for byte (after the one-line ``% GENERATED`` header);
* a quick resample of rows whose verdicts did not change (conditioning, mpmath control, dimensions, window near
  pi) agrees with the stored values at the criterion-2 tolerance rtol 1e-6 above 1e-12 (H conditioning at shape
  4-5 carries the former rounding ~1e-11 of the basis values).
"""
import json

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json
from minimal_kan_bench.suites.approx_e import _bs_blocks as BB
from minimal_kan_bench.tasks.base import get_task

from ._exp_copy import analyse_copy, body, exp_dir, raw, tables

NAME = "basis-stability"
EXP = exp_dir(NAME)
RAW_ST = raw(NAME, "E15-stability.json")
RAW_SC = raw(NAME, "E15-scale.json")
TABLES = ("table-e15-stability.tex", "table-e15-shift.tex", "table-e15-scale.tex", "table-e15-range.tex")


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "basis-stability" and "E15" in cfg.aliases and cfg.task == "basis-stability"
    task = get_task(cfg)
    assert len(task.cells()) == 219
    keys = {(r["cell"], r["seed"]) for r in task.stored_records()}
    assert keys == {(c.key, s) for c, s in task.jobs()}


def test_analyse_reproduces_stored(tmp_path):
    out, res = analyse_copy(NAME, tmp_path)
    st, sc = json.load(open(RAW_ST)), json.load(open(RAW_SC))
    assert list(res["stability"]) == list(st) and list(res["scale"]) == list(sc)
    assert compare_json(st, res["stability"], rtol=0.0) == []
    assert compare_json(sc, res["scale"], rtol=0.0) == []
    for t in TABLES:
        new = (out / "results" / "tables" / t).read_text().split("\n", 1)[1]
        assert new == body(f"{tables(NAME)}/{t}")


@pytest.mark.parametrize("block,rows", [("families", range(25)), ("scale", range(0, 18, 4)),
                                        ("mp_control", range(4)), ("dimensions", range(3)), ("pi_fine", (0, 10, 20))])
def test_quick_resample_unchanged_blocks(block, rows):
    """Rows whose values do not depend on the former chain arithmetic (see MIGRATION.md): conditioning,
    den_min/chain_min in the classical frame, mpmath control, dimensions, the window near pi (verdicts); scale rows with shape <= 4 (ok_H at 5.0 flips, MIGRATION.md)."""
    st, sc = json.load(open(RAW_ST)), json.load(open(RAW_SC))
    from minimal_kan_bench.suites.approx_e._bs_task import legacy_rows
    stored = legacy_rows(st, sc)[block]
    for i in rows:
        new = json.loads(json.dumps(BB.compute(block, BB.specs(block)[i], "classical")))
        old = stored[i]
        if block == "pi_fine":
            assert all(new[f"ok_{n}"] == old[f"ok_{n}"] for n in (10, 20, 40))
            continue
        diffs = compare_json(old, new, rtol=1e-6, atol=1e-12, ignore=(r"^config$", r"^gate_repro$", r"^gate_reasons$",
                                                                        r"^pou_err$", r"^repro_err$", r"^c1_jump$",
                                                                        r"^min_val$", r"^repro_[BTH]$"))
        assert diffs == [], (block, i, diffs[:3])
