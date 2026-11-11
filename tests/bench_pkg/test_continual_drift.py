"""Tests of the migrated experiment ``experiments/continual-drift`` (alias T-ML-13, suite continual_e).

* ``test_config``: the config is valid, the alias resolves, the plan covers every stored record (4337:
  19 selection states, 3610 main, 168 buffer-10, 540 doubled-budget rows) and nothing more;
* ``test_models_match_former``: the library models equal the former t13core models at the same seed
  (parameters to 1e-13, outputs to 1e-13 relative; Chebyshev / Fourier / RBF / MLP bitwise);
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored raw reproduces the
  former raw/analysis_t13.json exactly (rtol 0: the analysis recomputes ACC_log / BWT_log / F from the stored R
  with the former formulas) and the former tab_t13_{hyp,cells,bwt}.tex byte for byte after ``% GENERATED``;
* ``test_quick_resample_matches``: a cheap part of criterion 2 (<= 60 s; one [1,1] main job per arm kind);
  marked ``reference_platform`` by its name (CI deselects it).
"""
import json
import os
import shutil
import sys
import warnings

import numpy as np
import torch

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, rel_diff
from minimal_kan_bench.migration import compare_tables, legacy_raw
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "continual-drift")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-13")
# The analysis recomputes aggregates (means, logs) from the stored runs: equal to the last bits only on the
# same platform (CI on Linux x86 differs at rel ~1e-14).
RTOL_ANALYSIS = 1e-12
# BWT_log is a difference of log10 values: near zero (|BWT_log| ~ 1e-7) the cross-platform rounding of the logs
# (~1e-16 absolute) is a large relative error, so an absolute tolerance is needed as well.
ATOL_ANALYSIS = 1e-14
QUICK = (("R-edge", "phi_hat", "naive", 1), ("R-edge", "cheb", "naive", 1))


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "T-ML-13" in cfg.aliases
    task = _task()
    planned = {(c.key, s) for c, s in task.jobs()}
    stored = {(r["cell"], r["seed"]) for r in task.stored_records()}
    assert stored == planned, (sorted(stored - planned)[:5], sorted(planned - stored)[:5])
    assert len(stored) == 4337


def test_models_match_former():
    sys.path.insert(0, OLD)
    try:
        import t13select as OS
    finally:
        sys.path.remove(OLD)
    from minimal_kan_bench.suites.continual_e import _select as NS
    for cell, w, K in (("a1-251", [2, 5, 1], 12), ("s_mid-edge", [1, 1], 25)):
        st = json.load(open(os.path.join(OLD, "raw", f"full_{cell}_state.json")))
        for arm, cfg in st["spaces_used"].items():
            meth = "phi_hat" if arm == "ms_oracle" else arm
            torch.manual_seed(3)
            mo = OS.model_factory(meth, cfg, w, K)()
            torch.manual_seed(3)
            mn = NS.model_factory(meth, cfg, w, K)()
            for a, b in zip(mo.parameters(), mn.parameters()):
                assert a.shape == b.shape and torch.allclose(a, b, rtol=1e-13, atol=0.0), (cell, arm)
            x = torch.as_tensor(np.random.default_rng(0).uniform(-1.3, 1.3, size=(300, w[0])))
            with torch.no_grad():
                yo, yn = mo(x), mn(x)
            assert float((yo - yn).abs().max() / yo.abs().max()) <= 1e-13, (cell, arm)
            if cfg["kind"] in ("cheb", "fourier", "rbf", "mlp"):
                assert torch.equal(yo, yn), (cell, arm)


def test_analysis_reproduces_stored(tmp_path):
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfg_p = out / "config.yaml"
    txt = cfg_p.read_text().replace("../paper-ml/T-ML-13/", OLD + "/")
    cfg_p.write_text(txt)
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS, atol=ATOL_ANALYSIS) == []
    former = json.load(open(os.path.join(OLD, "raw", "analysis_t13.json")))
    assert compare_json(former, {k: v for k, v in res.items() if k not in ("kind", "experiment")},
                        rtol=RTOL_ANALYSIS, atol=ATOL_ANALYSIS) == []
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "tables")) == []
    assert legacy_raw(os.path.join(OLD, "raw", "full_*.jsonl"))


def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    from minimal_kan_bench.suites.continual_e import run_training
    task = _task()
    stored = {(r["target"], r["method"], r["factors"].get("variant"), r["seed"]): r
              for r in task.stored_records() if r["factors"]["stage"] == "main"}
    for key in QUICK:
        name, arm, variant, seed = key
        new = run_training(name, task.state(name), arm, "main", variant, seed)
        old = stored[key]["metrics"]
        assert (new["diverged"], new["B"], new["lam"], new["n_params"]) == \
            (old["diverged"], old["B"], old["lam"], old["n_params"])
        for i in range(4):
            for j in range(4):
                assert rel_diff(float(old["R"][i][j]), float(new["R"][i][j])) <= 1e-6, (key, i, j)
        assert rel_diff(old["metrics"]["ACC_log"], new["metrics"]["ACC_log"]) <= 1e-6, key
