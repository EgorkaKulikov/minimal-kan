"""The live runner and its readers agree on configuration and dependency identity."""
import json
from importlib import metadata
from types import SimpleNamespace

import pytest
import yaml

from minimal_kan_bench.cli import main
from minimal_kan_bench.config import load_config
from minimal_kan_bench.execution import ExecutionInputs, execution_base
from minimal_kan_bench.plan import ExperimentPlan
from minimal_kan_bench.provenance import versions


@pytest.fixture
def config(tmp_path):
    obj = {"name": "tiny", "task": "regression", "task_params": {"n_train": 12, "n_test": 16},
           "methods": [{"name": "mlp", "params": {"hidden": [3]}}], "targets": ["f_T"],
           "seeds": {"data": 1, "init": [1]}, "budget": {"steps": 2, "check_every": 1},
           "stop": {"metric": "train"}, "metrics": ["rmse_test"]}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(obj), encoding="utf-8")
    return obj


def test_cli_uses_selected_config_for_all_commands(tmp_path, config):
    alternate = tmp_path / "alternate.yaml"
    alternate.write_text(yaml.safe_dump(dict(config, output="alternate-results")), encoding="utf-8")
    (tmp_path / "analysis.yaml").write_text("metric: rmse_test\naggregate: mean\n", encoding="utf-8")
    for command in ("run", "analyse", "verify", "resample"):
        assert main([command, str(alternate)]) == 0
    result = json.loads((tmp_path / "alternate-results/analysis.json").read_text(encoding="utf-8"))
    assert result["n_records"] == 1
    assert result["aggregate"] == "mean"
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("dependency", ["pykan", "efficient-kan", "scipy", "sktime"])
def test_live_hash_changes_with_computational_dependency(tmp_path, config, monkeypatch, dependency):
    plan = ExperimentPlan(load_config(tmp_path))
    cell, _ = plan.jobs[0]
    distribution = metadata.distribution
    revision = "1.0"

    def fake_dist(name):
        if name == dependency:
            return SimpleNamespace(version=revision, read_text=lambda _: None)
        return distribution(name)

    monkeypatch.setattr(metadata, "distribution", fake_dist)
    row_versions = versions()
    first = ExecutionInputs()
    old_hash = execution_base(plan.cfg, plan.task, cell, first)
    revision = "2.0"
    assert execution_base(plan.cfg, plan.task, cell, ExecutionInputs()) != old_hash
    assert first.manifest()["versions"][dependency] == "1.0"
    assert versions() == row_versions and dependency not in row_versions
