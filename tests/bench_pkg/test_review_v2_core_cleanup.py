"""Review v2 cleanup of the bench core: no task stubs (AR-8 / CL-9), lsq-sweep is a registered analysis
kind (AR-8), one JSONL reader in the core (CL-6)."""
import importlib.util
import inspect
import json
import warnings

from minimal_kan_bench import analysis as AN
from minimal_kan_bench import registry as R


def test_task_stubs_removed():
    assert importlib.util.find_spec("minimal_kan_bench.tasks.stubs") is None
    R.names("task")
    assert {"regression", "lsq-sweep", "forecasting", "ode", "timing", "continual"} <= set(R.names("task"))


def test_lsq_sweep_is_a_registered_analysis_kind():
    R.names("task")
    from minimal_kan_bench.lsq import analysis as LA
    from minimal_kan_bench.lsq import tables as LT
    assert AN.ANALYSIS_KINDS["lsq-sweep"] == (LA.analyse_records, LT.render)
    src = inspect.getsource(AN)
    assert '"lsq-sweep"' not in src and "from .lsq" not in src


def test_lsq_load_uses_the_runner_reader(tmp_path):
    from minimal_kan_bench.lsq.analysis import load
    rows = [{"target": "t", "method": "B", "P_budget": p} for p in (20, 10)]
    p = tmp_path / "nodes.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n" + '{"target": "t", "meth')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        by = load(str(p))
    assert [r["P_budget"] for r in by[("t", "B")]] == [10, 20]
    assert any("truncated" in str(x.message) for x in w)
