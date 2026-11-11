"""Tests of the migrated experiment ``experiments/shape-estimation`` (alias E8).

* ``test_config``: the config is valid, the alias resolves, the plan covers every stored record;
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored raw data reproduces the
  stored analysis (rtol 1e-12: medians and ratios are recomputed), every section of the former raw files
  E8-shape.json / E810-fixups.json, and the stored tables byte for byte after the ``% GENERATED`` line;
* ``test_quick_resample_matches``: a cheap part of criterion 2 (Q1 cells, evaluation grid, gradient checks).
  Its name starts with ``test_quick_resample`` so it is marked ``reference_platform`` and CI deselects it.
"""
import json
import os
import shutil
import warnings

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.migration import classify_diffs, compare_tables, legacy_raw
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "shape-estimation")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E8")         # former directory, read in place
RTOL_ANALYSIS = 1e-12
QUICK_CELLS = ("T|e8:sin(2)|part=q1,n=10,seed=11", "H|e8:sinh(3)|part=q1,n=10,seed=12",
               "B|e8:kink|part=cgrid,n=20,n_eval=2001", "T|e8:none|part=grad,n=20",
               "H|e8:none|part=grad,n=20", "T|e8:none|part=decay,theta=4.0")


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "E8" in cfg.aliases
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = {r["cell"] for r in task.stored_records()}
    assert stored <= planned, sorted(stored - planned)[:5]
    assert len(stored) == 250


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfg_path = out / "config.yaml"
    txt = cfg_path.read_text(encoding="utf-8").replace("../paper-ml/E8/raw/", os.path.join(OLD, "raw") + "/")
    cfg_path.write_text(txt, encoding="utf-8")
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS) == []
    for name in ("E8-shape.json", "E810-fixups.json"):
        former = json.load(open(os.path.join(OLD, "raw", name)))
        for key, val in former.items():
            assert compare_json(val, res[key], rtol=RTOL_ANALYSIS) == [], (name, key)
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "tables")) == []
    assert legacy_raw(os.path.join(OLD, "raw", "E8*.json"))


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    stored = {r["cell"]: r for r in task.stored_records()}
    fresh = []
    for c in task.cells():
        if c.key in QUICK_CELLS:
            out = task.run_step(c, 0, 0)
            fresh.append(dict(stored[c.key], metrics=out["metrics"]))
    assert len(fresh) == len(QUICK_CELLS)
    rep = compare_records([stored[k] for k in QUICK_CELLS], fresh, rtol=1e-6, atol=1e-12, fields=("metrics",),
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore) + (r"^rel_err$",))
    cl = classify_diffs(rep)
    assert cl["ok"], cl["counts"]
