"""Config schema validation and registries of minimal_kan_bench."""
import pytest

from minimal_kan_bench import ConfigError, load_config
from minimal_kan_bench import registry as R

BASE = {"name": "x", "task": "regression", "methods": [{"name": "minimal-kan", "label": "T",
                                                         "params": {"family": "T"}}, "mlp"],
        "targets": ["f_T"], "seeds": {"data": 1, "init": [1, 2]}, "budget": {"steps": 10}}


def _cfg(**kw):
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    d.update(kw)
    return d


def test_valid_config_roundtrip():
    c = load_config(_cfg(aliases=["T-ML-X"], seeds={"data": [1, 2], "init": {"range": [1, 4]}}))
    assert c.seeds.data == [1, 2] and c.seeds.init == [1, 2, 3]
    assert [m.key for m in c.methods] == ["T", "mlp"] and c.aliases == ["T-ML-X"]
    assert c.stop.metric == "val" and c.stop.tol is None


@pytest.mark.parametrize("patch, msg", [
    ({"task": "nope"}, "unknown task"),
    ({"methods": [{"name": "nope"}]}, "unknown method"),
    ({"targets": ["nope"]}, "unknown target"),
    ({"metrics": ["nope"]}, "unknown metric"),
    ({"budget": {"steps": 0}}, "steps"),
    ({"budget": {"steps": 10, "optimizer": "sgd"}}, "optimizer"),
    ({"budget": {"steps": 10, "extend_to": 5}}, "extend_to"),
    ({"stop": {"metric": "test", "tol": 1e-12}}, "TEST"),
    ({"stop": {"metric": "val", "tol": 1e-12}}, "n_val"),
    ({"seeds": {"data": 1}}, "init"),
    ({"methods": ["mlp", "mlp"]}, "duplicate"),
    ({"bogus": 1}, "unknown keys"),
])
def test_invalid_configs_name_the_field(patch, msg):
    with pytest.raises(ConfigError, match=msg):
        load_config(_cfg(**patch))


def test_legacy_stop_on_test_is_explicit():
    c = load_config(_cfg(stop={"metric": "test", "tol": 1e-12, "legacy_stop_on_test": True}))
    assert c.stop.legacy_stop_on_test


def test_registry_contents_and_aliases():
    assert {"regression", "forecasting", "ode", "timing", "continual"} <= set(R.names("task"))
    assert {"minimal-kan", "chebyshev-kan", "bspline-kan", "mlp", "efficient-kan", "pykan"} <= \
        set(R.names("method"))
    assert R.get("method", "ms") is R.get("method", "minimal-kan")
    assert R.REGISTRY.has("target", "f_T+0.05") and not R.REGISTRY.has("target", "f_Tx")
    with pytest.raises(ValueError, match="already registered"):
        R.register("metric", "rmse_test")(lambda m, d: 0.0)


def test_stub_tasks_raise():
    from minimal_kan_bench.tasks.base import Cell
    stubs = [e.name for e in R.REGISTRY.entries("task") if "[interface only]" in e.doc]
    if not stubs:   # forecasting, ode, timing, continual: all implemented by suites
        pytest.skip("no interface-only task types left")
    c = load_config(_cfg(task=stubs[0]), validate=False)
    with pytest.raises(NotImplementedError, match="phase 3"):
        R.get("task", stubs[0])(c).run_cell(Cell("mlp", "f_T"), 1)
