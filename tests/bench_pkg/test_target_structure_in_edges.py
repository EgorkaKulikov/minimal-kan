"""Migration of EC3 + EC3x + EX3 (experiments/kan2) to experiments/target-structure-in-edges (suite edge_structure_e)."""
import json
import os
import shutil
import warnings

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, compare_records
from minimal_kan_bench.migration import TRAINING_FIELDS, classify_diffs, compare_tables
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "target-structure-in-edges")
OLD = os.path.join(ROOT, "experiments", "kan2")
RTOL_ANALYSIS = 1e-12          # medians / percentiles / D^ext are recomputed (lstsq) from stored numbers and edges
TABLES = ["EC3-summary.txt", "EC3-sep-extended.txt", "EX3-extended.txt", "EX3-extended.json"]
# deterministic cells ([2,1] LSQ, S6-a exact start) and one trained net (sep [2,2,1] B seed 1, ~8 s)
QUICK = (("ec3:spec|ec3:add|arch=21,run=EC3", 0), ("ec3:B|ec3:comp|arch=21,run=EC3", 0),
         ("ec3:spec-i|ec3:sepE|arch=241,run=EC3", 0), ("ec3:B|ec3:sep|arch=221,run=EC3", 1))


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert {"EC3", "EC3x", "EX3"} <= set(cfg.aliases) and cfg.task == "edge-structure"
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = task.stored_records()
    assert len(stored) == 572 and {r["cell"] for r in stored} == planned
    assert len(list(task.jobs())) == 572
    ex = [r for r in stored if r["factors"]["run"] != "EC3"]
    assert len(ex) == 200 and all(r["metrics"].get("edges") is not None for r in ex)


def _analyse(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cp = out / "config.yaml"
    cp.write_text(cp.read_text().replace("../kan2/raw/", os.path.join(OLD, "raw") + "/"))
    assert mkbench(["analyse", str(out)]) == 0
    return out, json.load(open(out / "results" / "analysis.json"))


def _without_tables(d):
    return {k: v for k, v in d.items() if k != "tables"}


def test_analysis_reproduces_stored(tmp_path):
    # Platform-independent: numbers and verdicts. The rendered tables also contain rounding-level
    # calibration residuals (lstsq, ~1e-15, platform BLAS dependent); they are compared byte for byte
    # only on the reference platform (test_tables_byte_identical).
    out, res = _analyse(tmp_path)
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(_without_tables(stored), _without_tables(res), rtol=RTOL_ANALYSIS, atol=1e-14) == []
    a, b, y = res["H-EC3a main"], res["H-EC3b main"], res["H-EC3y"]
    assert (a["testable"], a["fails"], a["holds"]) == (2, 2, 0)
    assert b["verdict"] == "no testable cell" and b["testable"] == 0
    assert res["H-EC3a secondary"]["fails"] == 6 and res["H-EC3b secondary"]["verdict"] == "refuted"
    assert y["H"] == "REFUTED" and y["testable"] == 3 and (y["equal_E"], y["differ_E"]) == (160, 0)


@pytest.mark.reference_platform
def test_tables_byte_identical(tmp_path):
    out, res = _analyse(tmp_path)
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS, atol=1e-14) == []
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "raw"), TABLES,
                          suffixes=(".txt", ".json")) == []
    ex = open(os.path.join(OLD, "raw", "EX-summary.txt"), encoding="utf-8").read()
    assert (out / "results" / "tables" / "EX-summary-EX3.txt").read_text() in ex


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    stored = {(r["cell"], r["seed"]): r for r in task.stored_records()}
    cells = {c.key: c for c in task.cells()}
    old = [stored[k] for k in QUICK]
    fresh = [dict(r, **{k: v for k, v in task.run_step(cells[r["cell"]], r["seed"], 0).items()
                        if k in ("node", "metrics")}) for r in old]
    rep = compare_records(old, fresh, rtol=1e-6, atol=1e-12, fields=("node", "metrics"), ignore=(r"^t_sec$",))
    cl = classify_diffs(rep, training_fields=TRAINING_FIELDS)
    assert cl["ok"], cl["counts"]
