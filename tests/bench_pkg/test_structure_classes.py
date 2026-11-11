"""Migration of E16 to the bench (experiments/structure-classes, suite approx_e, task structure-classes).

* the config is valid and resolves by its alias; the plan equals the stored cells and seeds;
* the E16 targets equal the former normalised targets (common_e56 and the local targets of run_e16_structure);
* ``mkbench analyse`` on the stored cells reproduces both former raw files exactly (rtol 0) and the three
  published tables byte for byte (after the one-line ``% GENERATED`` header);
* a quick resample (ceilings, one L = 1 training run, one 10-seed L = 2 cell) agrees with the stored values.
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
EXP = os.path.join(ROOT, "experiments", "structure-classes")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E16")
RAW = os.path.join(OLD, "raw", "E16-structure.json")
RAW_L2 = os.path.join(OLD, "raw", "E16-l2-seeds.json")
TABLES = ("table-e16-structure.tex", "table-e16-mixed.tex", "table-e16-l2.tex")

pytestmark = pytest.mark.skipif(not (os.path.isfile(RAW) and os.path.isfile(RAW_L2)),
                                reason="stored E16 cells not present")


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "structure-classes" and "E16" in cfg.aliases
    assert cfg.task == "structure-classes" and cfg.budget.steps == 1200
    task = get_task(cfg)
    assert len(task.cells()) == 48 + 48 + 30 + 30
    assert len(list(task.jobs())) == 48 + (48 + 30) * 3 + 30
    keys = {(r["cell"], r["seed"]) for r in task.stored_records()}
    assert keys == {(c.key, s) for c, s in task.jobs()}


def test_targets_equal_former_normalised_targets():
    sys.path.insert(0, os.path.join(OLD, "scripts"))
    sys.path.insert(0, os.path.join(ROOT, "experiments", "paper-ml", "common"))
    try:
        import run_e16_structure as e16
    finally:
        sys.path.pop(0)
        sys.path.pop(0)
    g = torch.Generator().manual_seed(5)
    for nm in e16.TARGETS_E16:
        key = "e:mixed1d_md" if nm == "mixed1d" else f"e:{nm}"
        new, old = get("target", key), e16.target_of(nm)
        x = torch.rand(300, old.d, generator=g, dtype=torch.float64)
        assert new.scale == old.scale and torch.equal(new(x), old(x)), nm
        assert new.structure == old.structure and new.matched == old.matched and new.formula == old.formula


def test_analyse_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfgp = out / "config.yaml"
    cfgp.write_text(cfgp.read_text().replace("../paper-ml/E16/raw/E16-structure.json", RAW)
                    .replace("../paper-ml/E16/raw/E16-l2-seeds.json", RAW_L2))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    st, l2 = json.load(open(RAW))["data"], json.load(open(RAW_L2))["data"]
    assert list(res["structure"]) == list(st) and list(res["l2_seeds"]) == list(l2)
    assert compare_json(st, res["structure"], rtol=0.0) == []
    assert compare_json(l2, res["l2_seeds"], rtol=0.0) == []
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
    picks = [("H(k=1.5)|e:mix2d_three|n=10,part=ceiling", 0), ("cubic|e:mixed1d_md|n=10,part=ceiling", 0),
             ("T(g=4)*|e:comp2d_poly|n=10,part=ceiling", 0), ("B|e:mixed1d_md|n=10,part=train,L=1", 2),
             ("cubic|e:comp2d_exp|n=10,part=seeds10,L=2", 0)]
    for key, seed in picks:
        r = _fresh(cells[key], seed)
        assert r["status"] == "ok", r.get("error")
        s = stored[(key, seed)]
        a = s["metrics"].get("rmse_test", s["metrics"].get("values"))
        b = r["metrics"].get("rmse_test", r["metrics"].get("values"))
        tol = 1e-6 if "ceiling" in key else 1e-5
        assert compare_json(a, b, rtol=tol) == [], (key, a, b)
        assert compare_json(s["node"], r["node"], rtol=1e-12) == [], key
