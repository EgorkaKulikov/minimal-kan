"""Regression tests for journal errors and archived timing runs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from minimal_kan_bench.cli import main
from minimal_kan_bench.config import load_config
from minimal_kan_bench.plan import ExperimentPlan
from minimal_kan_bench.runner import _live_records, run_sweep
from minimal_kan_bench.suites.timing_e import _t12c_analysis as A, _t12c_plan as P

EXP = Path(__file__).resolve().parents[2] / "experiments"


@pytest.mark.parametrize("experiment", ["edge-training-stability", "target-structure-in-edges"])
def test_failed_model_build_is_not_resumed_as_success(monkeypatch, tmp_path, experiment):
    from minimal_kan_bench.suites.edge_structure_e import _run
    from minimal_kan_bench.suites.kan2_compare_e import _train

    plan = ExperimentPlan(load_config(EXP / experiment))
    cell, seed = plan.jobs[0]

    def fail(*a, **kw):
        raise RuntimeError("test model build failure")

    if experiment == "target-structure-in-edges":
        monkeypatch.setattr(_run.N, "build", fail)
    else:
        monkeypatch.setattr(_train, "setup", lambda *a: {"d": 1, "tau": 0.1, "tau_src": "test"})
        monkeypatch.setattr(_train.N, "build", fail)
    raw = str(tmp_path / "runs.jsonl")
    row, = run_sweep(plan.cfg.to_dict(), plan.cfg.root, cell, seed, [], out_path=raw, execution_base="test")
    assert row["status"] == "error" and "test model build failure" in row["traceback"]
    assert _live_records(plan, raw, True, {(cell.key, seed): cell}, {cell.key: row["execution_hash"]}) == {}


def test_nan_training_is_still_a_scientific_outcome(monkeypatch):
    from minimal_kan_bench.suites.kan2_compare_e import _train as T

    monkeypatch.setattr(T.N, "build", lambda *a: None)
    monkeypatch.setattr(T.N, "n_params", lambda _: 1)
    monkeypatch.setattr(T, "err", lambda *a: 1.0)
    monkeypatch.setattr(T, "train", lambda *a: ([["adam", 1, float("nan")]], None, 0.0, "nan"))
    row = T.run_seed({}, "B", 1)
    assert row["status"] == "nan" and row["fail"] and row["error"] is None


def test_archived_timing_does_not_read_live_param_efficiency_inputs():
    cfg = load_config(EXP / "edge-evaluation-cost")
    cfg.task_params.pop("param_efficiency")
    rows = ExperimentPlan(cfg).task.stored_records()
    assert len(A._series(rows, "p4")[1]) == 3712


def test_timing_series_stay_separate_and_must_match_their_plan():
    run, other = "p4", "new"
    layer = ("phi_hat", "T", {"gamma": 3.0}, 8)
    key = P.layer_key(*layer)
    block = {"kind": "cell", "target": "c_test", "eps": 1e-5, "d_in": 1,
             "roles": {key: ["phi_hat"]}, "layers": [layer]}
    plan = {"cells": [], "fam_of": {}, "blocks": [block]}
    row = {**{k: block[k] for k in ("kind", "target", "eps", "d_in")},
           "block": 0, "threads": 1, "prec": "f64", "method": "phi_hat", "family": "T",
           "shape": layer[2], "K": 8, "roles": ["phi_hat"], "fwd_min": 10.0}

    def records(run, attempt):
        return [{"method_name": "t12c-plan", "factors": {"run": run}, "status": "ok", "metrics": plan},
                {"method_name": "t12c-time", "factors": {"run": run, "block": 0, "threads": 1, "prec": "f64"},
                 "status": "ok", "metrics": {"plan_sha256": P.plan_digest(plan), "attempts": [attempt]}}]

    archived = records(run, row)
    oversampled = archived + records(other, dict(row, fwd_min=1.0))
    with pytest.raises(ValueError, match="select a series"):
        A._series(oversampled, None)
    assert A._series(oversampled, run) == (plan, [row])
    assert A._series(oversampled, other)[1][0]["fwd_min"] == 1.0
    with pytest.raises(ValueError, match="does not match its plan"):
        A._series(records(run, dict(row, shape={"gamma": 4.0})), run)
    live = records(run, row)
    for r in live:
        r.update(timing_environment="host-a", execution_hash="stamped")
    assert A._series(live, run) == (plan, [row])
    with pytest.raises(ValueError, match="mixed timing environments"):
        A._series(live + [dict(live[1], timing_environment="host-b")], run)
    del live[1]["timing_environment"]
    with pytest.raises(ValueError, match="missing or mixed timing environments"):
        A._series(live, run)
    mismatched = deepcopy(archived)
    mismatched[0]["metrics"]["cells"].append({"target": "changed"})
    with pytest.raises(ValueError, match="timing plan digest"):
        A._series(mismatched, run)


def test_e14_cli_resamples_archive_not_live_queue(capsys, monkeypatch):
    from minimal_kan_bench.suites.timing_e import _e14_blocks as B

    cfg_path = EXP / "training-time" / "config.yaml"
    plan = ExperimentPlan(load_config(cfg_path))
    assert plan.jobs == ()
    stored = {r["cell"]: r["metrics"] for r in plan.task.stored_records()}
    calls = []

    def measure(self, task, cell, seed):
        calls.append(cell.key)
        return {"metrics": dict(stored[cell.key], ceiling_e0=1., best_over_ceiling=1., unreachable_at_n={})}

    monkeypatch.setattr(B.M2, "run_step", measure)
    assert main(["resample", str(cfg_path), "--cells", "1", "--steps", "1"]) == 0
    assert len(calls) == 1 and "run=c61f005" in calls[0]
    assert "1 steps compared" in capsys.readouterr().out


def test_timing_resume_only_reuses_measurements_on_the_same_host(tmp_path, monkeypatch):
    from minimal_kan_bench import provenance, runner
    from minimal_kan_bench.analysis import experiment_records
    from minimal_kan_bench.suites.timing_e._task import TimingTask

    cfg = load_config(EXP / "training-time")
    cfg.task_params["runs"] = {"new": None}
    raw = str(tmp_path / "runs.jsonl")
    host = "host-a"
    monkeypatch.setattr(provenance.platform, "node", lambda: host)
    # A system without an accessible MAC can report a fresh random node per worker.
    random_nodes = iter(range(1 << 40, (1 << 40) + 100))
    monkeypatch.setattr(provenance.uuid, "getnode", lambda: next(random_nodes))
    block = SimpleNamespace(name="e14-m1", run_step=lambda *args: {"metrics": {"host": host}})
    monkeypatch.setattr(TimingTask, "block", lambda self, cell: block)
    plan = ExperimentPlan(cfg)
    key = plan.jobs[0][0].key
    opts = dict(out_path=raw, select=lambda cell, seed: cell.key == key, provenance=False)

    assert runner.run(cfg, **opts)["ok"] == 1
    assert runner.run(cfg, **opts)["skipped_done"] == 1
    host = "host-b"
    assert runner.run(cfg, **opts)["ok"] == 1
    first, second = runner.read_records(raw)
    assert first["execution_hash"] != second["execution_hash"]
    assert first["timing_environment"] != second["timing_environment"]
    assert experiment_records(cfg, raw) == [second]
