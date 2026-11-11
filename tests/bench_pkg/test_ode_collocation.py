"""Migration of ES1 / ES3 (experiments/kan2) to experiments/ode-boundary-layer, ode-closed-form (suite ode_e)."""
import json
import os
import shutil
import warnings

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, compare_records
from minimal_kan_bench.migration import classify_diffs, compare_tables
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OLD = os.path.join(ROOT, "experiments", "kan2")
EXPS = {"ode-boundary-layer": ("ES1", 1248), "ode-closed-form": ("ES3", 184)}
QUICK = 12


def _exp(n):
    return os.path.join(ROOT, "experiments", n)


@pytest.mark.parametrize("name", sorted(EXPS))
def test_config(name):
    cfg = load_config(_exp(name))
    alias, n = EXPS[name]
    assert alias in cfg.aliases and cfg.task == "ode"
    task = get_task(cfg)
    planned = {c.key for c in task.cells()}
    stored = {r["cell"] for r in task.stored_records()}
    assert len(planned) == n and stored == planned


@pytest.mark.parametrize("name", sorted(EXPS))
def test_analysis_reproduces_stored(tmp_path, name):
    out = tmp_path / "exp"
    shutil.copytree(_exp(name), out, ignore=shutil.ignore_patterns("results"))
    cp = out / "config.yaml"
    cp.write_text(cp.read_text().replace("../kan2/raw/", os.path.join(OLD, "raw") + "/"))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(_exp(name), "results", "analysis.json")))
    assert compare_json(stored, res, rtol=1e-12) == []
    names = os.listdir(out / "results" / "tables")
    assert names and compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "tables"), names) == []


@pytest.mark.parametrize("name", sorted(EXPS))
def test_quick_resample_matches(name):
    warnings.simplefilter("ignore")
    task = get_task(load_config(_exp(name)))
    stored = task.stored_records()
    pick = stored[:: max(1, len(stored) // QUICK)][:QUICK]
    fresh = [dict(r, **{k: v for k, v in task.run_step(next(c for c in task.cells() if c.key == r["cell"]), 0, 0)
                        .items() if k in ("node", "metrics")}) for r in pick]
    rep = compare_records(stored, fresh, rtol=1e-6, atol=1e-12, fields=("node", "metrics"),
                          ignore=(r"^t_sec$",))
    assert classify_diffs(rep)["ok"], rep["diffs"][:3]
