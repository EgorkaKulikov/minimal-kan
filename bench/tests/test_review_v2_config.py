"""Review v2 fixes of the config schema: numeric coercion (BG-03), incomplete config (AR-3)."""
import os

import pytest
import yaml

from minimal_kan_bench import ConfigError, load_config
from minimal_kan_bench.cli import main as mkbench
from minimal_kan_bench.runner import run

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = {"name": "x", "task": "regression", "methods": ["mlp"], "targets": ["f_T"],
        "seeds": {"data": 1, "init": [1]}, "budget": {"steps": 10}}


def _yaml(tmp_path, text):
    p = tmp_path / "config.yaml"
    p.write_text(text)
    return str(p)


def test_yaml_scientific_notation_is_a_float(tmp_path):
    p = _yaml(tmp_path, yaml.safe_dump(BASE)[:-1] + "\n" + "budget: {steps: 10, lr: 1e-3, time_s: 2e1}\n"
              "stop: {metric: train, tol: 1e-12, tols: [1e-3]}\n")
    c = load_config(p)
    assert isinstance(c.budget.lr, float) and c.budget.lr == 1e-3
    assert isinstance(c.stop.tol, float) and c.stop.tol == 1e-12
    assert c.budget.time_s == 20.0 and c.stop.tols == [1e-3]


@pytest.mark.parametrize("patch, field", [
    ({"budget": {"steps": 10, "lr": "fast"}}, "budget.lr"),
    ({"budget": {"steps": "many"}}, "budget.steps"),
    ({"budget": {"steps": 10, "check_every": 2.5}}, "budget.check_every"),
    ({"stop": {"metric": "train", "tol": "small"}}, "stop.tol"),
    ({"stop": {"metric": "train", "tols": [1e-3, "x"]}}, "stop.tols"),
])
def test_non_numeric_fields_are_named(patch, field):
    with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
        load_config(dict(BASE, **patch))


def _shape_estimation_without(tmp_path, keep):
    with open(os.path.join(ROOT, "experiments", "shape-estimation", "config.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["methods"] = [m for m in cfg["methods"] if m["label"] in keep]
    d = tmp_path / "experiments" / "se"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    return d


def test_incomplete_config_is_a_config_error(tmp_path):
    d = _shape_estimation_without(tmp_path, {"B"})
    cfg = load_config(d)
    with pytest.raises(ConfigError, match="methods"):
        run(cfg, provenance=False, out_path=str(tmp_path / "r.jsonl"), log=lambda m: None)


def test_incomplete_config_cli_rc(tmp_path, capsys):
    d = _shape_estimation_without(tmp_path, {"B"})
    assert mkbench(["run", str(d), "--limit", "1"]) == 2
    assert "config error" in capsys.readouterr().err
