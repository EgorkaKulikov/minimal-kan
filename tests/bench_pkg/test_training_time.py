"""Tests of the migrated experiment ``experiments/training-time`` (alias E14).

* ``test_config``: the config is valid, the alias resolves, every stored record is a planned cell, and the
  three stored runs are complete (3 M1 + 10 M2 + 3 M3 cells each);
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored runs reproduces the
  stored analysis (rtol 0: the summaries are recomputed from stored numbers by the former arithmetic), the M1
  summaries stored in each former raw file (rtol 0) and the former table byte for byte after ``% GENERATED``;
* ``test_quick_resample_matches``: the non-time fields (epochs and RMSE at the tolerances, best RMSE, LSQ
  ceiling, number of coefficients) of cheap M2 cells; times are not compared (timing experiment).
"""
import json
import os
import shutil
import warnings

import yaml

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.migration import classify_diffs, compare_tables, legacy_raw
from minimal_kan_bench.suites.timing_e._e14_analysis import stored_summary_diffs
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "training-time")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E14")       # former directory, read in place
RTOL_ANALYSIS = 0.0
# cheap M2 cells of the rerun2-tdef run (the c61f005 file stores no ceiling fields); M2 values do not depend
# on the run (identical in the three stored files)
QUICK_CELLS = ("M2|e14:harm1d|run=rerun2-tdef,family=cheb,n=20", "M2|e14:poly1d|run=rerun2-tdef,family=cheb,n=20",
               "M2|e14:harm1d|run=rerun2-tdef,family=T,n=20", "M2|e14:poly1d|run=rerun2-tdef,family=B,n=20")


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "E14" in cfg.aliases
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = [r["cell"] for r in task.stored_records()]
    assert set(stored) <= planned, sorted(set(stored) - planned)[:5]
    assert len(stored) == len(set(stored)) == 3 * 16 == len(planned)
    assert list(task.jobs()) == []                    # every run is stored: mkbench run measures nothing


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfg = yaml.safe_load(open(out / "config.yaml", encoding="utf-8"))
    cfg["task_params"]["runs"] = {k: os.path.normpath(os.path.join(EXP, v))
                                  for k, v in cfg["task_params"]["runs"].items()}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS) == []
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "tables")) == []
    for run, path in cfg["task_params"]["runs"].items():
        raw = legacy_raw(path)[0]                      # the former raw is read in place
        assert stored_summary_diffs(res, raw, run) == []
        assert compare_json(raw["m3"], res["runs"][run]["m3"], rtol=0.0, ignore=()) == []
    # the tdef run is the root copy of the former raw directory
    assert legacy_raw(os.path.join(OLD, "raw", "E14-timing.json")) == \
        legacy_raw(cfg["task_params"]["runs"]["rerun2-tdef"])


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    stored = {r["cell"]: r for r in task.stored_records()}
    fresh = []
    for c in task.cells():
        if c.key in QUICK_CELLS:
            out = task.run_step(c, stored[c.key]["seed"], 0)
            fresh.append(dict(stored[c.key], metrics=out["metrics"]))
    assert len(fresh) == len(QUICK_CELLS)
    rep = compare_records(list(stored.values()), fresh, rtol=1e-6, atol=1e-12, fields=("metrics",),
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore))
    # rule 3a: best / E0 where the ceiling E0 itself is below 1e-12 (machine level) is compared by outcome only
    tiny = {k for k, r in stored.items() if (r["metrics"].get("ceiling_e0") or 1.0) < 1e-12}
    rep["diffs"] = [d for d in rep["diffs"] if not (d["cell"] in tiny and d["path"] == "metrics.best_over_ceiling")]
    cl = classify_diffs(rep)
    assert cl["ok"], cl["counts"]
    for r in fresh:                       # the outcome: tolerance reached / unreachable at n, as stored
        assert r["metrics"]["unreachable_at_n"] == stored[r["cell"]]["metrics"]["unreachable_at_n"]
