"""Migration of T-ML-10 (pilot and check N5) to the bench (experiments/equal-budget-baselines, suite baselines_e).

* ``test_config``: the config is valid, the alias resolves, the plan equals the stored rows (768 + 320 + 16);
* ``test_parameter_matching_equals_former``: sizes and P_act of every stored row (analytic count) and the
  trainable parameters of built models (pilot cells) equal the former records;
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored rows reproduces the stored
  ``pilot_summary.json`` and ``n5_rbf_summary.json`` at rtol 0 (pure recomposition of stored numbers);
* ``test_quick_resample_matches``: a cheap part of criterion 2 (rivals without minimal-spline edges and one N5
  job, bit-for-bit on the reference platform).
"""
import json
import os
import shutil
import warnings

import pytest
import yaml

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json
from minimal_kan_bench.migration import classify_diffs, legacy_raw
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "equal-budget-baselines")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-10")
RAW = os.path.join(OLD, "raw")
QUICK = (("mlp|t10:a1|part=pilot,P=100,cfg=6", 102), ("cheb|t10:a1|part=pilot,P=100,cfg=0", 101),
         ("rbf|t10:comp2d_harm|part=n5,P=100,cfg=5,ln=0", 4))
COMPARED = ("rmse_train_0", "rmse_train_2000", "rmse_val_2000", "rmse_train_10000", "rmse_val_10000",
            "size", "P_act", "P_model", "diverged", "epochs_done", "nonfinite_at", "job_status")

pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(RAW, "pilot.jsonl")),
                                reason="stored T-ML-10 rows not present")


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert cfg.name == "equal-budget-baselines" and "T-ML-10" in cfg.aliases
    task = _task()
    jobs = {(c.key, s) for c, s in task.jobs()}
    stored = {(r["cell"], r["seed"]) for r in task.stored_records()}
    assert len(jobs) == 768 + 320 + 16 and stored == jobs


def test_parameter_matching_equals_former():
    import torch
    from minimal_kan_bench.suites.baselines_e import _models as M
    torch.set_default_dtype(torch.float64)
    built = 0
    for r in legacy_raw([os.path.join(RAW, "pilot.jsonl"), os.path.join(RAW, "n5_rbf.jsonl")]):
        w = M.ARCH[r["target"]]
        m = M.match_params(r["method"], r["cfg"], w, r["P"], layernorm=bool(r.get("rbf_layernorm", False)))
        if r["status"] != "ok":
            assert m is None, r["key"]
            continue
        assert m == (r["size"], r["P_act"]), r["key"]
        if r["seed"] == 101 and "rbf_layernorm" not in r:
            torch.manual_seed(1)
            assert M.n_trainable(M.build(r["method"], r["cfg"], w, r["size"])) == r["P_model"], r["key"]
            built += 1
    assert built == 244


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfg = yaml.safe_load(open(out / "config.yaml"))
    cfg["task_params"]["legacy_raw"] = {k: os.path.normpath(os.path.join(EXP, v))
                                        for k, v in cfg["task_params"]["legacy_raw"].items()}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    assert mkbench(["--root", str(tmp_path), "analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    assert compare_json(json.load(open(os.path.join(RAW, "pilot_summary.json"))), res["pilot_summary"], rtol=0) == []
    assert compare_json(json.load(open(os.path.join(RAW, "n5_rbf_summary.json"))), res["n5_summary"], rtol=0) == []
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    res.pop("experiment"), stored.pop("experiment")
    assert compare_json(stored, res, rtol=0) == []
    for name in ("pilot-ranking.md", "n5-rbf.md"):
        assert (out / "results" / "tables" / name).read_text() == open(
            os.path.join(EXP, "results", "tables", name)).read()


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    task = _task()
    stored = {(r["cell"], r["seed"]): r for r in task.stored_records()}
    cells = {c.key: c for c in task.cells()}
    diffs = []
    for key, seed in QUICK:
        new = task.run_step(cells[key], seed, 0)["metrics"]
        old = stored[(key, seed)]["metrics"]
        for f in COMPARED:
            for d in compare_json(old.get(f), new.get(f), rtol=1e-6, atol=1e-12, path=f):
                diffs.append(dict(d, cell=key))
    cl = classify_diffs({"diffs": diffs, "unmatched": []})
    assert cl["ok"], diffs
