"""Migration of E4 / E4b to the bench (experiments/shape-tolerance, suite training_e, task shape-tolerance).

* the config is valid and resolves by its alias; the plan equals the stored cells;
* the e347 targets equal the former normalised targets (core.targets + common_e347.normalize_target);
* ``mkbench analyse`` on the stored cells reproduces the five former raw files exactly (rtol 0) and the five
  published tables byte for byte (after the one-line ``% GENERATED`` header);
* a quick resample (least-squares cells, one training cell, one E4b cell) agrees with the stored values.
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
EXP = os.path.join(ROOT, "experiments", "shape-tolerance")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E4")
RAW = {"shape": "e4-shape.json", "tolerance": "e4-tolerance.json", "tolerance_lower": "e4-tolerance-lower.json",
       "two_regimes": "e4-two-regimes.json", "init": "e4b-init.json"}
TABLES = ("table-e4-detune.tex", "table-e4-width.tex", "table-e4-tolerance.tex", "table-e4-two-regimes.tex",
          "table-e4b-init.tex")

pytestmark = pytest.mark.skipif(not all(os.path.isfile(os.path.join(OLD, "raw", f)) for f in RAW.values()),
                                reason="stored E4 cells not present")


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "shape-tolerance" and "E4" in cfg.aliases
    assert cfg.task == "shape-tolerance" and cfg.budget.steps == 2000
    task = get_task(cfg)
    assert len(task.cells()) == 321
    keys = {(r["cell"], r["seed"]) for r in task.stored_records()}
    assert keys == {(c.key, s) for c, s in task.jobs()}


def test_targets_equal_former_normalised_targets():
    sys.path.insert(0, os.path.join(ROOT, "experiments", "paper-ml", "common"))
    try:
        from common_e347 import normalize_target
        from minimal_kan.core.targets import get_target
    finally:
        sys.path.pop(0)
    g = torch.Generator().manual_seed(5)
    x = torch.rand(300, 1, generator=g, dtype=torch.float64)
    for nm in ("poly1d", "harm1d", "exp1d", "mixed1d"):
        new, old = get("target", f"e347:{nm}"), normalize_target(get_target(nm), 1.0)
        assert torch.equal(new(x), old(x)), nm


def test_analyse_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfgp = out / "config.yaml"
    cfgp.write_text(cfgp.read_text().replace("../paper-ml/E4/raw/", os.path.join(OLD, "raw") + "/"))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    for key, f in RAW.items():
        assert compare_json(json.load(open(os.path.join(OLD, "raw", f))), res[key], rtol=0.0, ignore=()) == [], key
    for t in TABLES:
        new = (out / "results" / "tables" / t).read_text().split("\n", 1)[1]
        assert new == open(os.path.join(OLD, "tables", t)).read(), t


def _fresh(cell):
    from minimal_kan_bench.runner import run_sweep
    cfg = load_config(EXP)
    return run_sweep(cfg.to_dict(), cfg.root, cell, 0, [], only_steps=[0])[0]


def test_quick_resample_matches():
    cfg = load_config(EXP)
    task = get_task(cfg)
    stored = {r["cell"]: r for r in task.stored_records()}
    cells = {c.key: c for c in task.cells()}
    picks = ["T|e347:harm1d|part=lower,n=20,x=0.4,value=1.6",
             "T|e347:harm1d|part=reg,n=10,x=1.35,value=5.4",
             "H|e347:exp1d|part=scan,n=40,x=0.5,value=1.5",
             "T|e347:harm1d|part=bound,n=20,x=3.141592653589793,value=31.41592653589793",
             "B|e347:harm1d|part=reg,n=10,x=None,value=None",
             "H|e347:mixed1d|part=init,n=10,x=None,value=3.0,block=1,scheme=function,g0=trig"]
    for key in picks:
        r = _fresh(cells[key])
        assert r["status"] == "ok", r.get("error")
        s = stored[key]["metrics"]
        m = {k: v for k, v in r["metrics"].items() if k in s and k != "spread"}
        tol = 1e-5 if ("e1" in s or "err" in s) else 1e-6
        assert compare_json({k: s[k] for k in m}, m, rtol=tol) == [], (key, s, r["metrics"])
