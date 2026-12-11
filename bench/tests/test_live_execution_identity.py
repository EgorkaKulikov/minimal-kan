"""Live resume uses actual inputs; diagnostic replay still reads stored rows."""
import json
from pathlib import Path
import subprocess

import pytest
import yaml

from minimal_kan_bench.analysis import experiment_records
from minimal_kan_bench.cli import main
from minimal_kan_bench.config import ConfigError, config_from_dict, load_config
from minimal_kan_bench.provenance import execution_sources
from minimal_kan_bench.runner import read_records, run
from minimal_kan_bench.suites.forecasting_e import _external

CFG = {"name": "tiny", "task": "regression", "task_params": {"n_train": 12, "n_test": 16},
       "methods": [{"name": "mlp", "params": {"hidden": [3]}}], "targets": ["f_T"],
       "seeds": {"data": 1, "init": [1, 2]}, "budget": {"steps": 2, "check_every": 1},
       "stop": {"metric": "train"}, "metrics": ["rmse_test"]}


def _save(root, params):
    p = root / "config.yaml"
    p.write_text(yaml.safe_dump(params))
    return load_config(p)


def test_resample_selects_matching_record_before_deduplication(tmp_path, capsys):
    exp = tmp_path / "tiny"
    exp.mkdir()
    a = _save(exp, CFG)
    run(a, provenance=False)
    _save(exp, dict(CFG, budget=dict(CFG["budget"], steps=3)))
    argv = ["--root", str(tmp_path), "resample", "tiny", "--cells", "1", "--seeds", "2"]
    assert main(argv) == 1
    assert "no result for 2 selected record(s)" in capsys.readouterr().err
    assert run(load_config(exp), provenance=False)["jobs"] == 2
    _save(exp, CFG)
    capsys.readouterr()
    assert main(argv) == 0
    assert "2 jobs compared" in capsys.readouterr().out


def test_legacy_rows_are_offline_only_and_provenance_uses_loaded_checkout(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    cfg = config_from_dict(CFG, root=str(tmp_path))
    assert run(cfg)["ok"] == 2
    stamp = json.loads(next(Path(cfg.raw_path).parent.glob("PROVENANCE-*.json")).read_text())
    assert stamp["repo"] != str(tmp_path.resolve())
    for name, origin in execution_sources().items():
        assert stamp["execution"]["sources"][name]["origin"] == str(origin)
        assert len(stamp["execution"]["sources"][name]["sha256"]) == 64
    records = read_records(cfg.raw_path)
    for row in records:
        row.pop("execution_hash")
    Path(cfg.raw_path).write_text("".join(json.dumps(r) + "\n" for r in records))
    next(Path(cfg.raw_path).parent.glob("runs.jsonl.execution-*.json")).unlink()
    assert experiment_records(cfg) == records
    assert run(cfg, provenance=False)["ok"] == 2


def test_resume_fingerprints_actual_library_and_stub(tmp_path, monkeypatch):
    from minimal_kan_bench import execution

    sources = execution_sources()
    stub = tmp_path / "minimal_kan.py"
    stub.write_text("VERSION = 1\n")
    monkeypatch.setattr(execution, "execution_sources", lambda: dict(sources, minimal_kan=stub))
    cfg = config_from_dict(CFG, root=str(tmp_path))
    assert run(cfg, provenance=False)["ok"] == 2
    assert run(cfg, provenance=False)["jobs"] == 0
    stub.write_text("VERSION = 2\n")
    assert run(cfg, provenance=False)["ok"] == 2
    rows = read_records(cfg.raw_path)
    assert rows[0]["job_hash"] == rows[2]["job_hash"]
    assert rows[0]["execution_hash"] != rows[2]["execution_hash"]


def test_forecasting_uses_actual_csv_and_keeps_archived_baselines(tmp_path, monkeypatch, capsys):
    exp = tmp_path / "forecast"
    exp.mkdir()
    root = tmp_path / "external"
    dataset, method = "ETTh1", "A"
    csv_path = Path(_external.input_paths(str(root), dataset, method)[0])
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("1\n")
    archived = dict(tag="full", dataset=dataset, method="DLinear", seed=1, horizon=96,
                    lradj="type1", epochs=10, mse=7.0, wall_s=1.0)
    old_arm = dict(archived, method=method, seed=2, mse=9.0)
    (exp / "archive.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (archived, old_arm)))
    cfg = _save(exp, {"name": "forecast", "task": "forecasting", "targets": [dataset],
                      "methods": [{"name": "calendar-kan", "label": method},
                                  {"name": "tslib-model", "label": "DLinear"}],
                      "seeds": {"init": [1, 2], "data": [0]},
                      "task_params": {"repo_root": str(root), "legacy_raw": "archive.jsonl",
                                      "recompute_baselines": False}})
    from minimal_kan_bench.plan import ExperimentPlan, job_hash
    from minimal_kan_bench.common.jsonl import append_record

    def run_one(repo, data, horizon, meth, seed, lradj, epochs, **kwargs):
        assert meth == method, "archive-only baseline was scheduled"
        csv = Path(_external.input_paths(repo, data, meth)[0])
        return dict(mse=float(csv.read_text()), wall_s=1.0)

    monkeypatch.setattr(_external, "run_one", run_one)
    plan = ExperimentPlan(cfg)
    baseline = next(c for c, _ in plan.jobs if c.method == "DLinear")
    old_error = dict(cell=baseline.key, seed=1, step=0, status="error", job_hash=job_hash(cfg, baseline))
    Path(cfg.raw_path).parent.mkdir(parents=True)
    append_record(cfg.raw_path, old_error)
    assert {r["method"] for r in experiment_records(cfg)} == {"A", "DLinear"}
    assert run(cfg, limit=0, provenance=False)["jobs"] == 0
    assert [r["method"] for r in experiment_records(cfg)] == ["DLinear"]
    argv = ["--root", str(tmp_path), "run", cfg.name]
    assert main(argv) == 0
    rows = read_records(cfg.raw_path)
    assert all(r["method"] == method and r["metrics"]["mse"] == 1 for r in rows[1:])
    assert "0 errors" in capsys.readouterr().out
    assert run(cfg, provenance=False)["jobs"] == 0
    csv_path.write_text("2\n")
    assert run(cfg, limit=1, provenance=False)["ok"] == 1
    selected = experiment_records(cfg)
    assert [r["metrics"]["mse"] for r in selected if r["method"] == method] == [2]
    csv_path.write_text("1\n")
    assert run(cfg, provenance=False)["jobs"] == 0  # same config and inputs as the first launch
    selected = experiment_records(cfg)
    assert [r["metrics"]["mse"] for r in selected if r["method"] == method] == [1] * (len(rows) - 1)
    assert next(r for r in selected if r["cell"] == baseline.key)["metrics"]["mse"] == 7
    assert main(["--root", str(tmp_path), "resample", cfg.name, "--cells", "100", "--steps", "1"]) == 1
    assert "baseline rows are stored only" in capsys.readouterr().err
    csv_path.unlink()
    assert experiment_records(cfg) == selected   # offline: no external inputs required
    snapshot = next(Path(cfg.raw_path).parent.glob("runs.jsonl.execution-*.json"))
    snapshot.unlink()
    with pytest.raises(ConfigError, match="cannot read execution selection"):
        experiment_records(cfg)


def test_resample_refuses_changed_live_inputs(tmp_path, monkeypatch, capsys):
    from minimal_kan_bench.tasks.base import get_task

    exp = tmp_path / "tiny"
    exp.mkdir()
    cfg = _save(exp, CFG)
    data = exp / "data.csv"
    data.write_text("1")
    task = type(get_task(cfg))
    executed = []

    def run_cell(self, cell, seed):
        value = int(data.read_text())
        executed.append(value)
        return {"metrics": {"rmse_test": value}}

    monkeypatch.setattr(task, "input_paths", lambda self, cell: (str(data),))
    monkeypatch.setattr(task, "run_cell", run_cell)
    assert run(cfg, provenance=False)["ok"] == 2
    argv = ["--root", str(tmp_path), "resample", "tiny", "--cells", "1", "--seeds", "2"]
    data.write_text("2")
    assert main(argv) == 1
    assert "current execution inputs do not match" in capsys.readouterr().err
    assert executed == [1, 1]
    assert run(cfg, limit=1, provenance=False)["ok"] == 1
    assert main(argv) == 1  # only one of the selected seeds exists for data version 2
    assert "no result for 1 selected record(s)" in capsys.readouterr().err
    assert executed == [1, 1, 2, 2]
    data.write_text("1")
    assert run(cfg, provenance=False)["jobs"] == 0
    assert main(argv) == 0
    assert "2 jobs compared" in capsys.readouterr().out
    assert executed == [1, 1, 2, 2, 1, 1]


@pytest.mark.parametrize("value", ["false", 1, None])
@pytest.mark.parametrize("location", ["stop", "task_params"])
def test_legacy_stop_requires_yaml_boolean(tmp_path, capsys, value, location):
    exp = tmp_path / "tiny"
    exp.mkdir()
    params = dict(CFG, stop={"metric": "test", "tol": 1e-4, "legacy_stop_on_test": True})
    params[location] = dict(params[location], legacy_stop_on_test=value)
    (exp / "config.yaml").write_text(yaml.safe_dump(params))
    assert main(["--root", str(tmp_path), "run", "tiny"]) == 2
    assert f"{location}.legacy_stop_on_test" in capsys.readouterr().err


def test_timekan_fingerprints_its_own_csv_and_external_code(tmp_path):
    from minimal_kan_bench.execution import ExecutionInputs
    from minimal_kan_bench.plan import ExperimentPlan

    cfg = config_from_dict({"name": "forecast", "task": "forecasting", "targets": ["ETTh1"],
                            "methods": [{"name": "tslib-model", "label": "TimeKAN"}],
                            "seeds": {"init": [1], "data": [0]},
                            "task_params": {"repo_root": str(tmp_path), "recompute_baselines": True}})
    plan = ExperimentPlan(cfg)
    cell, _ = plan.jobs[0]
    actual = Path(plan.task.input_paths(cell)[0])
    tslib = Path(_external.input_paths(str(tmp_path), "ETTh1", "A")[0])
    for path in (actual, tslib):
        path.parent.mkdir(parents=True)
        path.write_text("1\n")
    initial = ExecutionInputs().for_cell(plan.task, cell)
    tslib.write_text("2\n")
    assert ExecutionInputs().for_cell(plan.task, cell) == initial
    actual.write_text("2\n")
    changed = ExecutionInputs().for_cell(plan.task, cell)
    assert changed != initial
    (actual.parents[2] / "run.py").write_text("VERSION = 2\n")
    assert ExecutionInputs().for_cell(plan.task, cell) != changed
