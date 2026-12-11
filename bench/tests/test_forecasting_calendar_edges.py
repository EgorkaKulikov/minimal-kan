"""Tests of the migrated experiment ``experiments/forecasting-calendar-edges`` (alias T-ML-11).

* ``test_config``: the config is valid, the alias resolves, the plan = the 580 former rows (all rc 0);
* ``test_analysis_reproduces_stored``: ``mkbench analyse`` reproduces the maintained summary exactly,
  retains the historical descriptive values and reproduces the three tables without changes;
* ``test_model_matches_former_core_model``: the bench CalendarKAN (minimal_kan.nn) has the parameter count,
  the initial weights, the forward pass and the gradients of the former model (core) for every arm;
* ``test_quick_resample_matches``: arm C, ETTh1 x H96, seed 1 through the pinned TSLib (several minutes)
  equals the stored row; skipped without the TSLib checkout (tools/setup_tslib.sh).  Marked ``slow``; the
  name also gives the ``reference_platform`` marker (CI deselects both).
"""
import json
import os
import warnings

import pytest
import torch

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.common.archived_records import legacy_raw
from minimal_kan_bench.tasks.base import get_task

from ._archive_checks import classify_diffs, compare_tables
from ._exp_copy import ROOT, analyse_copy, exp_dir, raw, reference, stored_analysis, tables
from ._golden import load

NAME = "forecasting-calendar-edges"
EXP = exp_dir(NAME)
RTOL_ANALYSIS = 0.0
QUICK_CELLS = ("C|ETTh1|horizon=96,lradj=type1,epochs=10",)


def _task():
    return get_task(load_config(EXP))


def test_config():
    cfg = load_config(EXP)
    assert "T-ML-11" in cfg.aliases
    task = _task()
    planned = {c.key for c in task.cells()}
    stored = task.stored_records()
    assert {r["cell"] for r in stored} <= planned
    assert len(stored) == len(list(task.jobs())) == 580


def test_analysis_reproduces_stored(tmp_path):
    out, res = analyse_copy(NAME, tmp_path)
    assert compare_json(stored_analysis(NAME), res, rtol=RTOL_ANALYSIS) == []
    with open(reference(NAME, "full-analysis.json")) as fh:
        former = json.load(fh)
    retired = {"outcome", "p", "ci", "ci_cov"}
    for current, historical in [(res[k], former[k]) for k in ("A_vs_B", "A_vs_C")] + [
        (res["secondary"][m], former["secondary"][m]) for m in ("D", "DLinear")
    ]:
        assert {k: current[k] for k in retired} == dict.fromkeys(retired)
        assert {k: v for k, v in current.items() if k not in retired} == {
            k: v for k, v in historical.items() if k not in retired
        }
    for field in ("wording_key", "wording_primary_filled", "holm_note"):
        assert res[field] is None
    assert "overlapping observations" in res["inference_note"]
    assert "0 of 8 cells for A, 8 for C" in res["wording_primary"]
    for key in ("protocol", "seeds", "X_vs_B", "X_vs_C", "X_p9_percent",
                "descriptive_vs_reported", "descriptive_note", "no_sota_claim", "supplementary"):
        assert res[key] == former[key]
    assert compare_tables(str(out / "results" / "tables"), tables(NAME)) == []
    assert legacy_raw(raw(NAME, "full.jsonl"))


def _grid(layer, tensors):
    out = torch.zeros(layer.n_out, layer.n_in, tensors[0].shape[1], dtype=torch.float64)
    for (q, p), (g, r) in layer._where.items():
        out[q, p] = tensors[g][r]
    return out


@pytest.mark.parametrize("freq", ["h", "t"])
@pytest.mark.parametrize("arm", ["A", "B", "C", "D"])
def test_model_matches_former_core_model(freq, arm):
    # former side: golden fixture of the former CalendarKAN (data/golden/make_golden_models.py)
    warnings.simplefilter("ignore")
    A, V = load("tml11_calendar")
    k = f"{freq}/{arm}"
    from minimal_kan_bench.suites.forecasting_e.model import CalendarKAN
    # the golden fixture was built under torch's default float32 (as the TSLib runs); experiment code sets
    # float64 for its process, so fix the default here (restored by the autouse fixture in conftest.py)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(1)
    new = CalendarKAN(96, 96, freq, arm, 48)
    assert sum(p.numel() for p in new.parameters() if p.requires_grad) == V[f"{k}/n_par"]
    assert len(new.names) == V[f"{k}/n_names"] and (new.cal is not None) == V[f"{k}/has_cal"]
    assert torch.equal(A[f"{k}/lag_coef"], new.lag.coefficients())
    assert torch.equal(A[f"{k}/lag_w_base"], new.lag.w_base)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(16, 96, 7, generator=g) * 2
    xm = torch.rand(16, 144, len(new.names), generator=g) - 0.5
    yn = new(x, None, None, xm)
    assert torch.allclose(A[f"{k}/y"], yn, rtol=0, atol=1e-6)            # float32 output of a float64 layer
    yn.pow(2).mean().backward()
    assert torch.allclose(A[f"{k}/lag_coef_grad"], _grid(new.lag, [p.grad for p in new.lag.params]),
                          rtol=0, atol=1e-15)
    if new.cal is not None:
        assert torch.allclose(A[f"{k}/cal_coef_grad"], _grid(new.cal, [p.grad for p in new.cal.params]),
                              rtol=0, atol=1e-15)


@pytest.mark.slow
def test_quick_resample_matches():
    warnings.simplefilter("ignore")
    if not os.path.isfile(os.path.join(ROOT, "third_party", "Time-Series-Library", "run.py")):
        pytest.skip("TSLib checkout missing (tools/setup_tslib.sh, extra [tslib])")
    task = _task()
    stored = {r["cell"]: r for r in task.stored_records() if r["seed"] == 1}
    fresh = []
    for c in task.cells():
        if c.key in QUICK_CELLS:
            out = task.run_step(c, 1, 0)
            fresh.append(dict(stored[c.key], metrics=out["metrics"]))
    assert len(fresh) == len(QUICK_CELLS)
    rep = compare_records([stored[k] for k in QUICK_CELLS], fresh, rtol=1e-6, atol=1e-12, fields=("metrics",),
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore))
    cl = classify_diffs(rep)
    assert cl["ok"], cl["counts"]
