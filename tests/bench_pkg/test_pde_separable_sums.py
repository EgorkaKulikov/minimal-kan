"""Migration of ES5 (experiments/kan2) to experiments/pde-separable-sums (suite pde_e)."""
import json
import os
import shutil
import warnings

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, compare_records
from minimal_kan_bench.migration import TRAINING_FIELDS, classify_diffs, compare_tables
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "pde-separable-sums")
OLD = os.path.join(ROOT, "experiments", "kan2")
RTOL_ANALYSIS = 1e-12          # medians are copies, paired ratios are recomputed
# deterministic (no training) cells: S6-a exact representation and A1 additive LSQ
QUICK_CELLS = ("pde:spec-i0|es5:P2|param=1,budget=none", "pde:A1d|es5:P2|param=1,budget=none",
               "pde:B-i0|es5:P4|param=8,budget=none")


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "ES5" in cfg.aliases and cfg.task == "pde-separable"
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = task.stored_records()
    assert len(stored) == 546 and {r["cell"] for r in stored} == planned


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cp = out / "config.yaml"
    cp.write_text(cp.read_text().replace("../kan2/raw/", os.path.join(OLD, "raw") + "/"))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS, atol=1e-14) == []
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "raw"), ["ES5-summary.txt"],
                          suffixes=(".txt",)) == []
    assert res["H-ES5.1"]["verdict"] == "CONFIRMED" and res["H-ES5.3"]["verdict"] == "CONFIRMED"
    h2 = res["H-ES5.2"]
    assert h2["verdict"] == "REFUTED" and h2["determined"] == 7
    assert [c["outcome"] for c in h2["cells"].values()].count("WIN") == 6
    assert h2["cells"]["P2 1"]["outcome"] == "PARITY"


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    stored = {r["cell"]: r for r in task.stored_records() if r["cell"] in QUICK_CELLS}
    cells = {c.key: c for c in task.cells()}
    fresh = [dict(r, **{k: v for k, v in task.run_step(cells[k_], 0, 0).items() if k in ("node", "metrics")})
             for k_, r in stored.items()]
    assert len(fresh) == len(QUICK_CELLS)
    rep = compare_records(list(stored.values()), fresh, rtol=1e-6, atol=1e-12, fields=("node", "metrics"),
                          ignore=(r"^t_sec$",))
    cl = classify_diffs(rep, training_fields=TRAINING_FIELDS)
    assert cl["ok"], cl["counts"]
