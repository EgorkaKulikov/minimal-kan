"""Live continual jobs consume the selection from their own execution plan."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from minimal_kan_bench import runner
from minimal_kan_bench.analysis import experiment_records
from minimal_kan_bench.cli import main
from minimal_kan_bench.config import load_config
from minimal_kan_bench.suites import continual_e


def _config(root, *, stages=("select", "main")):
    name = "s_low-edge"
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump({
        "name": "continual", "task": "continual", "targets": [name],
        "methods": [{"name": "t13-model", "label": arm}
                    for arm in ("select", *sorted({m for m, _ in continual_e.MAIN_VARIANTS}))],
        "seeds": {"init": [1], "data": [0]},
        "task_params": {"cells": [name], "stages": list(stages), "lr": 0.003,
                        "legacy_state": "full_*_state.json"},
    }))
    (root / f"full_{name}_state.json").write_text('{"lr": 0.01}')
    return load_config(path)


def _substitute_training(monkeypatch):
    monkeypatch.setattr(continual_e, "run_select", lambda name, lr: {"state": {"lr": lr}})
    monkeypatch.setattr(continual_e, "run_training", lambda name, state, *args: {"used_lr": state["lr"]})


def test_parallel_run_resolves_selection_before_spawning_training(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    _substitute_training(monkeypatch)

    # Keep the substituted workloads in-process while exercising real futures.
    monkeypatch.setattr(runner, "ProcessPoolExecutor",
                        lambda max_workers, mp_context: ThreadPoolExecutor(max_workers))

    # The old scheduler allowed training to run before select or to read the default journal.
    out = str(tmp_path / "other" / "runs.jsonl")
    summary = runner.run(cfg, out_path=out, workers=2, limit=2, provenance=False)
    assert summary["ok"] == 2 and summary["errors"] == 0
    rows = experiment_records(cfg, out)
    assert [r["method"] for r in rows] == ["select", "phi_hat"]
    assert rows[1]["metrics"]["used_lr"] == 0.003
    assert not Path(cfg.raw_path).exists()

    # Only these two jobs are selected for this resume; both are reused.
    summary = runner.run(cfg, out_path=out, workers=2, provenance=False,
                         select=lambda c, s: c.key in {r["cell"] for r in rows})
    assert summary["jobs"] == 0 and summary["skipped_done"] == 2


def test_zero_limit_without_resume_preserves_selected_training(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    _substitute_training(monkeypatch)
    assert runner.run(cfg, limit=2, provenance=False)["ok"] == 2
    journal = Path(cfg.raw_path)
    (selection,) = journal.parent.glob(f"{journal.name}.execution-*.json")
    previous = journal.read_bytes(), selection.read_bytes()
    rows = experiment_records(cfg)
    assert [r["method"] for r in rows] == ["select", "phi_hat"]

    summary = runner.run(cfg, limit=0, resume=False, provenance=False)
    assert summary["jobs"] == summary["errors"] == 0
    assert (journal.read_bytes(), selection.read_bytes()) == previous
    assert experiment_records(cfg) == rows


def test_failed_selection_cannot_use_archive_or_previous_success(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    _substitute_training(monkeypatch)
    assert runner.run(cfg, limit=2, provenance=False)["ok"] == 2
    assert main(["--root", str(tmp_path), "resample", str(tmp_path), "--cells", "10", "--steps", "1"]) == 0

    def fail(*args):
        raise RuntimeError("selection failed")

    monkeypatch.setattr(continual_e, "run_select", fail)
    summary = runner.run(cfg, resume=False, limit=2, provenance=False)
    assert summary["jobs"] == 1 and summary["ok"] == 0 and summary["errors"] >= 1
    assert "no successful result for this run" in capsys.readouterr().out
    assert all(r["method"] == "select" for r in experiment_records(cfg))


def test_training_only_plan_can_use_explicit_archived_input(tmp_path, monkeypatch):
    cfg = _config(tmp_path, stages=("main",))
    _substitute_training(monkeypatch)
    assert runner.run(cfg, limit=1, provenance=False)["ok"] == 1
    assert experiment_records(cfg)[0]["metrics"]["used_lr"] == 0.01


def test_interrupted_resume_keeps_complete_selection(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    _substitute_training(monkeypatch)
    assert runner.run(cfg, limit=2, provenance=False)["ok"] == 2
    rows = experiment_records(cfg)
    journal = Path(cfg.raw_path)
    (selection,) = journal.parent.glob(f"{journal.name}.execution-*.json")
    saved = selection.read_bytes()

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "_live_records", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run(cfg, provenance=False)
    assert selection.read_bytes() == saved
    assert experiment_records(cfg) == rows
