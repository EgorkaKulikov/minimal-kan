"""Tests of the migrated experiment ``experiments/edge-evaluation-cost`` (alias T-ML-12c).

* ``test_config``: the config is valid, the alias resolves, the stored run (3712 former rows) is read in
  place and every stored record belongs to the plan; the plan built from the stored param-efficiency
  analysis covers every block of the former run;
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored run reproduces the
  former ``analyse12c.json`` (ratios, medians, CIs recomputed from the stored minima -> rtol 1e-12) and the
  former tables ``tml12c_cost.tex`` / ``tml12c_curves.tex`` byte for byte after the ``% GENERATED`` line;
* ``test_quick_resample_matches``: a cheap non-time check (timing is machine-dependent, criterion 1 only):
  two 1-thread float64 blocks re-measured with one repetition give the same layers (K, family, shape,
  roles, operation and memory counts) as the stored rows.  Marked ``reference_platform`` by its name.
"""
import json
import os
import shutil

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.common.archived_records import legacy_raw
from minimal_kan_bench.tasks.base import get_task

from ._archive_checks import compare_tables
from ._exp_copy import analyse_copy, exp_dir, raw, reference, stored_analysis, tables

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NAME = "edge-evaluation-cost"
EXP = exp_dir(NAME)
RTOL_ANALYSIS = 1e-12
QUICK_CELLS = ("time|t12c:cells|run=p4,threads=1,prec=f64,block=0",
               "time|t12c:curves|run=p4,threads=1,prec=f64,block=48")


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "T-ML-12c" in cfg.aliases
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = task.stored_records()
    assert {r["cell"] for r in stored} <= planned
    rows = [a for r in stored if r["method_name"] == "t12c-time" for a in r["metrics"]["attempts"]]
    assert len(rows) == len(legacy_raw(raw(NAME, "time12c.jsonl"))) == 3712


def test_analysis_reproduces_stored(tmp_path):
    out, res = analyse_copy(NAME, tmp_path)
    assert compare_json(stored_analysis(NAME), res, rtol=RTOL_ANALYSIS) == []
    former = json.load(open(reference(NAME, "analyse12c.json")))
    assert compare_json(former, res, rtol=RTOL_ANALYSIS, ignore=DEFAULT_IGNORE + (r"^kind$", r"^summary$")) == []
    assert compare_tables(str(out / "results" / "tables"), tables(NAME)) == []
    assert res["hypotheses"]["HC-train"]["verdict"]["outcome"] == "win"
    assert res["hypotheses"]["HC-inf"]["verdict"]["outcome"] == "win"


def test_quick_resample_matches():
    task = _task()
    task.config.task_params.update(reps=1, t0=0.0, warm=0.0, max_tries=1, noise_check=False)
    stored = {r["cell"]: r for r in task.stored_records()}
    fresh = [dict(stored[c.key], metrics=task.run_step(c, stored[c.key]["seed"], 0)["metrics"])
             for c in task.cells() if c.key in QUICK_CELLS]
    assert len(fresh) == len(QUICK_CELLS)
    rep = compare_records(list(stored.values()), fresh, rtol=0.0,
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore))
    assert rep["ok"], rep["diffs"][:5]
