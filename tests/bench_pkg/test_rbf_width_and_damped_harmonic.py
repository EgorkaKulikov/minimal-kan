"""Migration of EX1 + EX2 (= EC5) + EC4 (experiments/kan2) to experiments/rbf-width-and-damped-harmonic
(suite kan2_compare_e/ex)."""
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
EXP = os.path.join(ROOT, "experiments", "rbf-width-and-damped-harmonic")
OLD = os.path.join(ROOT, "experiments", "kan2")
RTOL_ANALYSIS = 1e-12          # N_tol summaries, medians and ratios are recomputed from the stored records
QUICK = (("ex1:RBFw|ex1:ET:0.5,3", 0), ("ex2:B|ex2:ET15", 1), ("ex2:spec_hat_n|ex2:ET15", 1))


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert {"EX1", "EX2", "EC5", "EC4"} <= set(cfg.aliases) and cfg.task == "kan2-ex"
    task = _task()
    stored = task.stored_records()
    assert len(stored) == 10 + 1 + 110
    assert {r["cell"] for r in stored} == {c.key for c in task.cells()}
    assert len(list(task.jobs())) == 121


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cp = out / "config.yaml"
    cp.write_text(cp.read_text().replace("../kan2/raw", os.path.join(OLD, "raw")))
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS, atol=1e-14) == []
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "raw"), ["EX-summary.txt"],
                          suffixes=(".txt",)) == []
    assert res["EX1"]["verdict"] == "REFUTED" and res["EX1"]["tab_C_params_rbf"] == {
        "WIN": 5, "ratio_below_2": 23, "not_comparable": 3, "both_fu": 2, "ill_cond_rule": 1, "total": 34}
    assert res["EX1"]["c_edge_total"] == [146, 425] and res["EX1"]["control_rbf_c1_max_rel"] == 0.0
    x = res["EX2"]
    assert x["recommendation_EC4"] == "depends on parameters" and x["H-EC5"] == "REFUTED"
    assert x["columns"] == {"E": {"WIN": 12}, "N_tol E@0.0001": {"PARITY": 8, "WIN": 4},
                            "N_tol E@1e-06": {"LOSS": 4, "PARITY": 4, "WIN": 4}, "t_tol": {"LOSS": 9, "PARITY": 3}}
    d = x["tab_C_damped"]                                   # new-kan2 sec8: 6.8e-5 vs 4.43e-2, 1600 vs 1500 steps
    assert round(d["E_spec_hat_n"], 6) == 6.8e-5 and round(d["E_B"], 4) == 0.0443
    assert (d["steps_to_tau_spec_hat_n"], d["steps_to_tau_B"]) == (1600, 1500)
    lsq = json.load(open(os.path.join(OLD, "raw", "EX2-lsq.json")))
    assert res["N_tol_ET15"] == lsq["N_tol"]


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
                          ignore=(r"^t$", r"t_train$", r"t_wall$"))
    cl = classify_diffs(rep, training_fields=TRAINING_FIELDS)
    assert cl["ok"], cl["counts"]
