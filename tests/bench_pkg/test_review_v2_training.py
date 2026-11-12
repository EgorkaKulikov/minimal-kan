"""Review v2 fixes of training and the regression task: check at cap/checkpoints (BG-09), reported state
restored (TS-5), external registry methods in float64 (BG-07), batch seeds (BG-08)."""
import pytest
import torch
import yaml

from minimal_kan_bench import ConfigError, load_config
from minimal_kan_bench.methods import build_method
from minimal_kan_bench.runner import read_records, run
from minimal_kan_bench.tasks.regression import make_data
from minimal_kan_bench.targets import get_target
from minimal_kan_bench.training import train


def _data(n=80):
    torch.set_default_dtype(torch.float64)
    return make_data(get_target("f_T"), 7, n, n, n_val=40)


def _model(seed=0):
    torch.manual_seed(seed)
    return build_method("mlp", [1, 1], {"hidden": [8]})


def test_cap_and_checkpoints_not_multiple_of_check_every_are_checked():
    r = train(_model(), _data(), init="none", steps=75, extend_to=150, check_every=50, checkpoints=[75],
              stop_metric="train")
    assert r["rmse_stop_at_cap"] is not None
    assert r["best_upto"]["75"]["epoch"] in (50, 75)
    assert 75 in [c[0] for c in r["curve"]] and r["stopped_at"] == 150


def test_divisible_budgets_keep_the_former_check_epochs():
    r = train(_model(), _data(), init="none", steps=100, check_every=25, checkpoints=[50],
              stop_metric="train", curve_points=10 ** 9)
    assert [c[0] for c in r["curve"]] == [25, 50, 75, 100]


class _Lin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def forward(self, x):
        return self.w * x.reshape(-1)


def test_model_holds_the_reported_state():
    """Adam with lr 0.3 overshoots y = 0.5 x, so the best check (min train RMSE) is not the last epoch;
    the returned model must hold that state (a missing load_state_dict(best_state) is caught)."""
    x = torch.linspace(-1, 1, 50, dtype=torch.float64).reshape(-1, 1)
    d = {"x_tr": x, "y_tr": 0.5 * x.reshape(-1)}
    m = _Lin()
    r = train(m, d, init="none", lr=0.3, steps=20, check_every=1, stop_metric="train", curve_points=10 ** 9)
    best = min(r["curve"], key=lambda c: c[2])
    assert r["best_epoch"] == best[0] < 20 and r["rmse_train"] == best[2]
    assert r["rmse_train"] < r["rmse_train_final"]
    with torch.no_grad():
        e = float(torch.sqrt(((m(x) - d["y_tr"]) ** 2).mean()))
    assert e == r["rmse_train"]


@pytest.mark.parametrize("name", ["efficient-kan", "pykan"])
def test_external_registry_methods_run_on_float64_data(name):
    pytest.importorskip("efficient_kan" if name == "efficient-kan" else "kan")
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        m = build_method(name, [1, 3, 1])
        assert torch.get_default_dtype() == torch.float32
        assert all(p.dtype == torch.float64 for p in m.parameters())
        x = torch.rand(10, 1, dtype=torch.float64)
        m(x).sum().backward()
    finally:
        torch.set_default_dtype(prev)


CFG = {"name": "b", "task": "regression", "task_params": {"n_train": 40, "n_test": 40},
       "methods": [{"name": "mlp", "params": {"hidden": [4]}}], "targets": ["f_T"],
       "seeds": {"data": 1, "init": [1, 2], "batch": [11, 12, 13]},
       "budget": {"steps": 4, "check_every": 2, "batch_size": 10}, "stop": {"metric": "train"},
       "metrics": ["rmse_test"]}


def _cfg(tmp_path, cfg):
    d = tmp_path / "e"
    d.mkdir(exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    return load_config(d)


def test_batch_seeds_are_a_design_factor(tmp_path):
    cfg = _cfg(tmp_path, CFG)
    s = run(cfg, provenance=False, log=lambda m: None)
    assert s["jobs"] == 6 and s["errors"] == 0
    recs = read_records(cfg.raw_path)
    assert sorted((r["seed"], r["batch_seed"]) for r in recs) == [(i, b) for i in (1, 2) for b in (11, 12, 13)]
    assert len({r["metrics"]["rmse_test"] for r in recs if r["seed"] == 1}) == 3


def test_one_batch_seed_keeps_cells_and_keys(tmp_path):
    cfg = _cfg(tmp_path, dict(CFG, seeds={"data": 1, "init": [1, 2], "batch": [11]}))
    run(cfg, provenance=False, log=lambda m: None)
    recs = read_records(cfg.raw_path)
    assert sorted(r["cell"] for r in recs) == ["mlp|f_T", "mlp|f_T"]
    assert {r["batch_seed"] for r in recs} == {11}


def test_batch_seeds_without_batch_size_are_refused(tmp_path):
    budget = {"steps": 4, "check_every": 2}
    cfg = _cfg(tmp_path, dict(CFG, budget=budget))
    with pytest.raises(ConfigError, match="batch_size"):
        run(cfg, provenance=False, log=lambda m: None)
