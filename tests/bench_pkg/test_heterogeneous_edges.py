"""Migration of E12 to the bench (experiments/heterogeneous-edges, suite layers_e).

* the config is valid and resolves by its alias; the cells cover every stored unit;
* ``mkbench analyse`` on the stored units reproduces the stored E12-hetero.json / E12-revision.json /
  E12-scan-all-n.json exactly (without meta) and the published tables byte for byte (after the
  ``% GENERATED`` line);
* a quick resample of least-squares cells agrees with the stored values within rel 1e-6 above the rounding
  level 1e-12 (exact fits are at machine precision, see MIGRATION.md).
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
EXP = os.path.join(ROOT, "experiments", "heterogeneous-edges")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "E12")
RAW = {k: os.path.join(OLD, "raw", f) for k, f in
       (("hetero", "E12-hetero.json"), ("revision", "E12-revision.json"), ("scan", "E12-scan-all-n.json"))}
TABLES = ("table-e12-hetero.tex", "table-e12-scan.tex", "table-e12-select.tex")

pytestmark = pytest.mark.skipif(not all(os.path.isfile(p) for p in RAW.values()),
                                reason="stored E12 raw not present")


def test_config_valid_and_alias():
    cfg = load_config(EXP)
    assert cfg.name == "heterogeneous-edges" and "E12" in cfg.aliases
    assert cfg.task == "layer-lsq" and cfg.budget is None
    task = get_task(cfg)
    cells = task.cells()
    # 4 x 6 x 3 + 2 x 3 x 5 + 3 + 11 + 6 + 6 + 6 + 2
    assert len(cells) == 72 + 30 + 3 + 11 + 6 + 6 + 6 + 2
    stored = task.stored_records()
    assert len(stored) == len(cells) and {r["cell"] for r in stored} == {c.key for c in cells}


def test_analyse_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfgp = out / "config.yaml"
    txt = cfgp.read_text()
    for k, p in RAW.items():
        txt = txt.replace(f"../paper-ml/E12/raw/{os.path.basename(p)}", p)
    cfgp.write_text(txt)
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    for k in ("hetero", "revision"):
        stored = {a: b for a, b in json.load(open(RAW[k])).items() if a != "meta"}
        assert compare_json(stored, {a: res[a] for a in stored}, rtol=0.0) == []
    assert compare_json(json.load(open(RAW["scan"])), res["scan_all_n"], rtol=0.0) == []
    for t in TABLES:
        new = (out / "results" / "tables" / t).read_text().split("\n", 1)[1]
        assert new == open(os.path.join(OLD, "tables", t)).read()


def test_quick_resample_matches():
    cfg = load_config(EXP)
    task = get_task(cfg)
    stored = task.stored_records()
    by = {c.key: c for c in task.cells()}
    pick = ["edges|he:mix2|config=uni-H,n=10", "edges|he:none2|config=hetero-TH,n=20",
            "edges|he:mix3|config=hetero-wrong,n=10", "stability|he:mix2|config=uni-B,variant=seed+1",
            "extension|he:mix2|n=20", "select|he:none2|n=20"]
    fresh = []
    for k in pick:
        fresh += run_sweep(cfg.to_dict(), cfg.root, by[k], 0, [], only_steps=[0])
    # cond (rank-deficient designs, cond2 1e14...1e16) and gap_orders = log10(best / hetero), whose denominator
    # is at machine precision, are compared by outcome in MIGRATION.md, not here.
    rep = compare_records(stored, fresh, rtol=1e-6, fields=("node", "metrics"), atol=1e-12,
                          ignore=(r"^timing$", r"^versions$", r"^utc$", r"^cond", r"^seconds$",
                                  r"^gap_orders$"))
    assert rep["compared"] == len(pick) and not rep["unmatched"]
    assert rep["diffs"] == []
