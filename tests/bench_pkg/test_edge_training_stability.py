"""Migration of EC2 training part (experiments/kan2) to experiments/edge-training-stability (suite kan2_compare_e)."""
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
EXP = os.path.join(ROOT, "experiments", "edge-training-stability")
OLD = os.path.join(ROOT, "experiments", "kan2")
RTOL_ANALYSIS = 1e-12          # medians are copies, ratios / quantiles are recomputed
# cheap [1,1] jobs (one edge, ~2 s each): (cell, seed)
QUICK = (("ec2:B|ec2:ET15", 1), ("ec2:theta|ec2:f2e2", 2), ("ec2:spec_hat|ec2:EP27", 1))


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "EC2" in cfg.aliases and cfg.task == "kan2-ec2"
    task = _task()
    stored = task.stored_records()
    assert len(stored) == 261 and {r["cell"] for r in stored} == {c.key for c in task.cells()}
    assert len(list(task.jobs())) == 261


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cp = out / "config.yaml"
    cp.write_text(cp.read_text().replace("../kan2/raw", os.path.join(OLD, "raw")))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS, atol=1e-14) == []
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "raw"), ["EC2-summary.txt"],
                          suffixes=(".txt",)) == []
    assert res["H-EC2a"]["verdict"] == "REFUTED"
    b = res["H-EC2b"]
    assert [b[k]["outcome"] for k in sorted(b)] == ["PARITY"] * 4
    assert [b[k]["nodal_worse"] for k in ("P1k2 theta", "P1k2 interp", "P2m2 theta", "P2m2 interp")] == [7, 8, 8, 10]
    assert b["P2m2 interp"]["p"] < 0.05 / 4 < b["P2m2 theta"]["p"]
    for f in sorted(os.listdir(os.path.join(OLD, "raw"))):        # part summaries = former raw summaries
        if f.startswith("EC2-") and f.endswith(".json"):
            d = json.load(open(os.path.join(OLD, "raw", f)))
            assert compare_json(d["summary"], res["part_summaries"][d["part"]], rtol=RTOL_ANALYSIS) == []


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    import torch
    torch.set_num_threads(2)            # the stored runs used 2 torch threads
    task = _task()
    cells = {c.key: c for c in task.cells()}
    stored = [r for r in task.stored_records() if (r["cell"], r["seed"]) in QUICK]
    fresh = [dict(r, **{k: v for k, v in task.run_step(cells[r["cell"]], r["seed"], 0).items()
                        if k in ("node", "metrics")}) for r in stored]
    assert len(fresh) == len(QUICK)
    rep = compare_records(stored, fresh, rtol=1e-6, atol=1e-12, fields=("node", "metrics"),
                          ignore=(r"t_train$", r"t_wall$", r"head_short$"))
    cl = classify_diffs(rep, training_fields=TRAINING_FIELDS)
    assert cl["ok"], cl["counts"]
