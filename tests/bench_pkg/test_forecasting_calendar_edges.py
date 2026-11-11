"""Tests of the migrated experiment ``experiments/forecasting-calendar-edges`` (alias T-ML-11).

* ``test_config``: the config is valid, the alias resolves, the plan = the 580 former rows (all rc 0);
* ``test_analysis_reproduces_stored``: criterion 1 -- ``mkbench analyse`` on the stored raw rows reproduces
  the former full-analysis.json exactly (recomposition of stored numbers: rtol 0) and the three former
  tables byte for byte after the ``% GENERATED`` line;
* ``test_model_matches_former_core_model``: the bench CalendarKAN (minimal_kan.nn) has the parameter count,
  the initial weights, the forward pass and the gradients of the former model (core) for every arm;
* ``test_quick_resample_matches``: arm C, ETTh1 x H96, seed 1 through the pinned TSLib (about 30 s on a quiet
  machine) equals the stored row; skipped without the TSLib checkout (extra [tslib], tools/setup_tslib.sh).
  The name gives the ``reference_platform`` marker (CI deselects it).
"""
import json
import os
import shutil
import sys
import warnings

import pytest
import torch

from minimal_kan_bench import load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.compare import DEFAULT_IGNORE, compare_json, compare_records
from minimal_kan_bench.migration import classify_diffs, compare_tables, legacy_raw
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "forecasting-calendar-edges")
OLD = os.path.join(ROOT, "experiments", "paper-ml", "T-ML-11")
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
    out = tmp_path / "exp"
    shutil.copytree(EXP, out, ignore=shutil.ignore_patterns("results"))
    cfg_p = out / "config.yaml"
    text = cfg_p.read_text().replace("../paper-ml/T-ML-11/raw/full.jsonl", os.path.join(OLD, "raw", "full.jsonl"))
    cfg_p.write_text(text)
    assert mkbench(["analyse", str(out)]) == 0
    res = json.load(open(out / "results" / "analysis.json"))
    stored = json.load(open(os.path.join(EXP, "results", "analysis.json")))
    assert compare_json(stored, res, rtol=RTOL_ANALYSIS) == []
    former = json.load(open(os.path.join(OLD, "raw", "full-analysis.json")))
    assert {k: v for k, v in res.items() if k not in ("kind", "experiment", "cell_stats")} == former
    assert compare_tables(str(out / "results" / "tables"), os.path.join(OLD, "tables")) == []
    assert legacy_raw(os.path.join(OLD, "raw", "full.jsonl"))


def _grid(layer, tensors):
    out = torch.zeros(layer.n_out, layer.n_in, tensors[0].shape[1], dtype=torch.float64)
    for (q, p), (g, r) in layer._where.items():
        out[q, p] = tensors[g][r]
    return out


@pytest.mark.parametrize("freq", ["h", "t"])
@pytest.mark.parametrize("arm", ["A", "B", "C", "D"])
def test_model_matches_former_core_model(freq, arm):
    warnings.simplefilter("ignore")
    sys.path.insert(0, os.path.join(ROOT, "src", "minimal_kan", "bench"))   # former module (parity only)
    try:
        from calendar_kan import CalendarKAN as Former
    finally:
        sys.path.pop(0)
    from minimal_kan_bench.suites.forecasting_e.model import CalendarKAN
    torch.manual_seed(1)
    old = Former(96, 96, freq, arm, 48)
    torch.manual_seed(1)
    new = CalendarKAN(96, 96, freq, arm, 48)
    n_par = [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in (old, new)]
    assert n_par[0] == n_par[1]
    assert torch.equal(old.lag.coef, new.lag.coefficients())
    assert torch.equal(old.lag.w_base, new.lag.w_base)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(16, 96, 7, generator=g) * 2
    xm = torch.rand(16, 144, len(old.names), generator=g) - 0.5
    yo, yn = old(x, None, None, xm), new(x, None, None, xm)
    assert torch.allclose(yo, yn, rtol=0, atol=1e-6)            # float32 output of a float64 layer
    yo.pow(2).mean().backward()
    yn.pow(2).mean().backward()
    assert torch.allclose(old.lag.coef.grad, _grid(new.lag, [p.grad for p in new.lag.params]),
                          rtol=0, atol=1e-15)
    if old.cal is not None:
        assert torch.allclose(old.cal.coef.grad, _grid(new.cal, [p.grad for p in new.cal.params]),
                              rtol=0, atol=1e-15)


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
