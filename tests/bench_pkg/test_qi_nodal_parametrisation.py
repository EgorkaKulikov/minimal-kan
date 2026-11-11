"""Tests of the migrated experiment ``experiments/qi-nodal-parametrisation`` (alias EQ1).

* ``test_config``: the config is valid, the alias resolves, the plan covers every stored record;
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored raw data reproduces the
  stored analysis (rtol 1e-12: medians, ratios and p-values are recomputed) and the former EQ1-summary.txt byte for
  byte;
* ``test_quick_resample_matches``: cheap part of criterion 2 (marked ``reference_platform`` by its name).
"""
import json
import os
import shutil
import warnings

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.migration import classify_diffs, legacy_raw
from minimal_kan_bench.tasks.base import Cell, get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "qi-nodal-parametrisation")
OLD = os.path.join(ROOT, "experiments", "kan2", "raw")      # former raw, read in place
RTOL_ANALYSIS = 1e-12


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "EQ1" in cfg.aliases
    task = _task()
    st = task.stored_records()
    assert {c.key for c in task.cells()} == {r["cell"] for r in st}
    assert sum(len(r["metrics"]["runs"]) for r in st if r["factors"]["part"] == "b") == 16320


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfg = (out / "config.yaml").read_text().replace("../kan2/raw/", OLD + "/")
    (out / "config.yaml").write_text(cfg)
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    res["experiment"] = stored["experiment"]
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS) == []
    new = (out / "results" / "tables" / "EQ1-summary.txt").read_text()
    assert new == open(os.path.join(OLD, "EQ1-summary.txt")).read()
    assert legacy_raw(os.path.join(OLD, "EQ1-a-rankdef.json"))


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    st = [r for r in task.stored_records() if r["factors"]["part"] in ("a-rankdef", "c")
          and r["factors"]["n"] == 5 and r["factors"]["optimizer"] == "gd_own"][:8]
    fresh = []
    for r in st:
        m = task.run_step(Cell(r["method"], r["target"], tuple(r["factors"].items())), 0, 0)["metrics"]
        fresh.append(dict(r, metrics=dict(r["metrics"], **m)))
    rep = compare_records(st, fresh, rtol=1e-6, atol=1e-12, fields=("metrics",),
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore))
    cl = classify_diffs(rep)
    assert len(fresh) == 8 and cl["ok"], cl["counts"]
