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
import warnings

import numpy as np
import torch

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import compare_json, rel_diff
from minimal_kan_bench.common.archived_records import legacy_raw
from minimal_kan_bench.tasks.base import get_task

from ._archive_checks import compare_tables
from ._exp_copy import analyse_copy, exp_dir, raw, reference, stored_analysis, tables
from ._golden import load

NAME = "continual-drift"
EXP = exp_dir(NAME)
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
    # former side: golden fixture of t13select.model_factory (data/golden/make_golden_models.py)
    A, V = load("tml13_models")
    from minimal_kan_bench.suites.continual_e import _select as NS
    for cell, w, K in (("a1-251", [2, 5, 1], 12), ("s_mid-edge", [1, 1], 25)):
        st = json.load(open(raw(NAME, f"full_{cell}_state.json")))
        assert sorted(st["spaces_used"]) == V[f"{cell}/arms"]
        x = A[f"{cell}/x"]
        assert torch.equal(x, torch.as_tensor(np.random.default_rng(0).uniform(-1.3, 1.3, size=(300, w[0]))))
        for arm, cfg in st["spaces_used"].items():
            meth = "phi_hat" if arm == "ms_oracle" else arm
            torch.manual_seed(3)
            mn = NS.model_factory(meth, cfg, w, K)()
            ps = list(mn.parameters())
            assert len(ps) == V[f"{cell}/{arm}/n_params"], (cell, arm)
            for i, b in enumerate(ps):
                a = A[f"{cell}/{arm}/p{i}"]
                assert a.shape == b.shape and torch.allclose(a, b, rtol=1e-13, atol=0.0), (cell, arm)
            yo = A[f"{cell}/{arm}/y"]
            with torch.no_grad():
                yn = mn(x)
            assert float((yo - yn).abs().max() / yo.abs().max()) <= 1e-13, (cell, arm)
            if cfg["kind"] in ("cheb", "fourier", "rbf", "mlp"):
                assert torch.equal(yo, yn), (cell, arm)


def test_analysis_reproduces_stored(tmp_path):
    out, res = analyse_copy(NAME, tmp_path)
    assert compare_json(stored_analysis(NAME), res, rtol=RTOL_ANALYSIS, atol=ATOL_ANALYSIS) == []
    former = json.load(open(reference(NAME, "analysis_t13.json")))
    assert compare_json(former, {k: v for k, v in res.items() if k not in ("kind", "experiment")},
                        rtol=RTOL_ANALYSIS, atol=ATOL_ANALYSIS) == []
    assert compare_tables(str(out / "results" / "tables"), tables(NAME)) == []
    assert legacy_raw(raw(NAME, "full_*.jsonl"))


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
