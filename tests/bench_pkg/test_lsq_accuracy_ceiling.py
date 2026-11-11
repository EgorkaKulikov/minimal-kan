"""Migration of E0 to the bench (experiments/lsq-accuracy-ceiling, suite approx_e).

* the config is valid and resolves by its alias;
* targets equal the former normalised targets (parity with ``experiments/paper-ml/common``);
* ``mkbench analyse`` on the stored cells reproduces the stored E0-matrix.json exactly and the published
  tables byte for byte (after the one-line ``% GENERATED`` header);
* a quick resample (a sample of cells) agrees with the stored cells within rel 1e-6 above the rounding
  level 1e-12 (matched pairs are at machine precision, see MIGRATION.md).
"""
import json
import os
import sys

import pytest
import torch

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json
from minimal_kan_bench.registry import get

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "lsq-accuracy-ceiling")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E0")
RAW = os.path.join(OLD, "raw", "E0-matrix.json")
TABLES = ("table-E0-matrix.tex", "table-E0-diagonal.tex", "table-E0-gamma-window.tex")

pytestmark = pytest.mark.skipif(not os.path.isfile(RAW), reason="stored E0 cells not present")


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "lsq-accuracy-ceiling" and "E0" in cfg.aliases
    assert cfg.task == "lsq-ceiling" and cfg.budget is None
    assert len(cfg.methods) == 10 and len(cfg.targets) == 9
    from minimal_kan_bench.tasks.base import get_task
    assert len(get_task(cfg).cells()) == 9 * 9 * 5 + 3 * 16


def test_targets_equal_former_normalised_targets():
    sys.path.insert(0, os.path.join(ROOT, "experiments", "paper-ml", "common"))
    try:
        from common import TARGETS_1D, edge_fn, normalized
    finally:
        sys.path.pop(0)
    u = torch.linspace(-1.0, 1.0, 1001, dtype=torch.float64)
    for nm in TARGETS_1D:
        new, old = get("target", f"e:{nm}"), normalized(nm)
        assert new.scale == old.scale
        assert torch.equal(new.edge(u), edge_fn(old)(u))


def test_analyse_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    import shutil
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfgp = out / "config.yaml"
    cfgp.write_text(cfgp.read_text().replace("../paper-ml/E0/raw/E0-matrix.json", RAW))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(RAW))
    assert compare_json(stored, {k: res[k] for k in stored}, rtol=0.0) == []
    for t in TABLES:
        new = (out / "results" / "tables" / t).read_text().split("\n", 1)[1]
        assert new == open(os.path.join(OLD, "tables", t)).read()


def test_quick_resample_matches(tmp_path):
    rep = tmp_path / "rs.json"
    mkbench(["resample", EXP, "--cells", "24", "--sample-seed", "7", "--atol", "1e-12",
             "--json-out", str(rep)])
    r = json.load(open(rep))
    assert r["compare"]["compared"] == 24 and not r["compare"]["unmatched"]
    assert r["compare"]["diffs"] == []
