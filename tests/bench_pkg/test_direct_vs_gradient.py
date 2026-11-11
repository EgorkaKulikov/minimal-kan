"""Migration of E13 to the bench (experiments/direct-vs-gradient, suite layers_e).

* the config is valid and resolves by its alias; the cells cover every stored unit;
* ``mkbench analyse`` on the stored units reproduces the stored E13-direct.json / E13-matched.json exactly and,
  on the raw the table was made from (c61f005, archived copy), the published table byte for byte (after the
  ``% GENERATED`` line); on the current (rerun2) raw only the timing column differs;
* a quick resample (direct solves, linearity, base term, short training runs) agrees with the stored values
  within rel 1e-6 above the rounding level 1e-12 (timings and cond2 of the rank-deficient designs not compared).
"""
import json
import os
import shutil

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, compare_records
from minimal_kan_bench.runner import run_sweep
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "direct-vs-gradient")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E13")
RAW = {"direct": os.path.join(OLD, "raw", "E13-direct.json"), "matched": os.path.join(OLD, "raw", "E13-matched.json")}
ARCH = {"direct": os.path.join(ROOT, "archive", "experiments", "raw", "E13-direct.json.c61f005.superseded"),
        "matched": os.path.join(ROOT, "archive", "experiments", "raw", "E13-matched.json.c61f005.superseded")}
TABLE = os.path.join(OLD, "tables", "table-e13-direct.tex")

pytestmark = pytest.mark.skipif(not all(os.path.isfile(p) for p in RAW.values()), reason="stored E13 raw not present")


def _analyse(tmp_path, raw):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfgp = out / "config.yaml"
    txt = cfgp.read_text()
    for k in ("direct", "matched"):
        txt = txt.replace(f"../paper-ml/E13/raw/E13-{k}.json", raw[k])
    cfgp.write_text(txt)
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    tab = (out / "results" / "tables" / "table-e13-direct.tex").read_text().split("\n", 1)[1]
    return res, tab


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "direct-vs-gradient" and "E13" in cfg.aliases
    assert cfg.task == "direct-vs-grad" and cfg.budget is None
    task = get_task(cfg)
    cells = task.cells()
    # direct 15 + 3, grad 15 x 8 + 3 x 5, linearity 2, residual 3
    assert len(cells) == 18 + 135 + 2 + 3
    stored = task.stored_records()
    assert len(stored) == len(cells) and {r["cell"] for r in stored} == {c.key for c in cells}


def test_analyse_reproduces_stored(tmp_path):
    res, tab = _analyse(tmp_path, RAW)
    assert compare_json(json.load(open(RAW["direct"])), res["E13_direct"], rtol=0.0, ignore=()) == []
    assert compare_json(json.load(open(RAW["matched"])), res["E13_matched"], rtol=0.0, ignore=()) == []
    assert all(res["verdicts"][f"H_{h}_supported"] for h in "ABCD")
    old = open(TABLE).read().splitlines()
    new = tab.splitlines()
    assert len(old) == len(new)
    # rerun2 raw: errors identical, only the speed-up column (timing) differs
    assert all(a.rsplit("&", 1)[0] == b.rsplit("&", 1)[0] for a, b in zip(old, new))


@pytest.mark.skipif(not all(os.path.isfile(p) for p in ARCH.values()), reason="archived c61f005 raw not present")
def test_table_byte_identical_on_its_raw(tmp_path):
    _, tab = _analyse(tmp_path, ARCH)
    assert tab == open(TABLE).read()


def test_quick_resample_matches():
    cfg = load_config(EXP)
    task = get_task(cfg)
    stored = task.stored_records()
    by = {c.key: c for c in task.cells()}
    pick = ["linearity|e13:harm|L=1", "linearity|e13:harm|L=2", "residual|e13:harm|n=20",
            "direct|e13:runge|run=main,edge=B,n=20", "direct|e13:harm|run=main,edge=H3,n=10",
            "direct|e13:harm|run=matched,edge=T8,n=40",
            "grad|e13:harm|run=matched,edge=T8,n=20,opt=lbfgs,epochs=100",
            "grad|e13:runge|run=main,edge=T4,n=10,opt=lbfgs,epochs=100"]
    fresh = []
    for k in pick:
        fresh += run_sweep(cfg.to_dict(), cfg.root, by[k], 0, [], only_steps=[0])
    rep = compare_records(stored, fresh, rtol=1e-6, fields=("node", "metrics"), atol=1e-12,
                          ignore=(r"^timing$", r"^versions$", r"^utc$", r"^sec", r"^seconds$", r"^cond$"))
    assert rep["compared"] == len(pick) and not rep["unmatched"]
    assert rep["diffs"] == [], rep["diffs"][:5]
