"""Migration of E5 to the bench (experiments/multidim-ceiling, suite approx_e, task md-ceiling).

* the config is valid and resolves by its alias; the plan has the stored cells;
* multivariate targets equal the former normalised targets of ``common_e56`` (scale, values, structure, match);
* ``mkbench analyse`` on the stored cells reproduces the stored E5-multidim.json exactly and the published
  tables byte for byte (after the one-line ``% GENERATED`` header);
* a quick resample (ceiling cells and cheap training runs) agrees with the stored values (rel 1e-6 above the
  machine level 1e-12 for the ceiling, rel 1e-5 for training, see MIGRATION.md).
"""
import json
import os
import shutil
import sys

import pytest
import torch

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json
from minimal_kan_bench.registry import get
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "multidim-ceiling")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E5")
RAW = os.path.join(OLD, "raw", "E5-multidim.json")
TABLES = ("table-E5-ceiling.tex", "table-E5-gain.tex")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored E5 cells not present")


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "multidim-ceiling" and "E5" in cfg.aliases
    assert cfg.task == "md-ceiling" and cfg.budget.steps == 1200
    task = get_task(cfg)
    assert len(task.cells()) == 8 * 6 + 8 * 6 + 2 * 6
    assert len(list(task.jobs())) == 48 + 60 * 3
    keys = {(r["cell"], r["seed"]) for r in task.stored_records()}
    assert keys == {(c.key, s) for c, s in task.jobs()}


def test_targets_equal_former_normalised_targets():
    sys.path.insert(0, os.path.join(ROOT, "experiments", "paper-ml", "common"))
    try:
        from common_e56 import TARGETS_MD, normalized
    finally:
        sys.path.pop(0)
    g = torch.Generator().manual_seed(5)
    for nm in TARGETS_MD:
        new, old = get("target", f"e:{nm}"), normalized(nm)
        x = torch.rand(300, old.d, generator=g, dtype=torch.float64)
        assert new.scale == old.scale and torch.equal(new(x), old(x))
        assert new.structure == old.structure and new.matched == old.matched


def test_analyse_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfgp = out / "config.yaml"
    cfgp.write_text(cfgp.read_text().replace("../paper-ml/E5/raw/E5-multidim.json", RAW))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(RAW))
    assert list(res["results"]) == list(stored)
    assert compare_json(stored, res["results"], rtol=0.0) == []
    for t in TABLES:
        new = (out / "results" / "tables" / t).read_text().split("\n", 1)[1]
        assert new == open(os.path.join(OLD, "tables", t)).read()


def _fresh(cell, seed):
    from minimal_kan_bench.runner import run_sweep
    cfg = load_config(EXP)
    return run_sweep(cfg.to_dict(), cfg.root, cell, seed, [], only_steps=[0])[0]


def test_quick_resample_matches():
    cfg = load_config(EXP)
    task = get_task(cfg)
    stored = {(r["cell"], r["seed"]): r for r in task.stored_records()}
    cells = {c.key: c for c in task.cells()}
    picks = [("H(k=1.5)|e:add2d_harm|n=10,part=ceiling", 0), ("cubic|e:add4d_harm|n=10,part=ceiling", 0),
             ("B|e:sep2d_exp|n=10,part=ceiling", 0), ("B|e:add2d_poly|n=10,part=train,L=1", 2),
             ("cubic|e:comp2d_exp|n=10,part=train,L=1", 1)]
    for key, seed in picks:
        r = _fresh(cells[key], seed)
        assert r["status"] == "ok", r.get("error")
        a, b = stored[(key, seed)]["metrics"]["rmse_test"], r["metrics"]["rmse_test"]
        tol = 1e-6 if "ceiling" in key else 1e-5
        assert abs(a - b) <= tol * abs(a), (key, a, b)
        assert r["node"]["structure"] == stored[(key, seed)]["node"]["structure"]
