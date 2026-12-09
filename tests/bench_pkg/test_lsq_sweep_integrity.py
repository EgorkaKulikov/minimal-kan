"""T-ML-12: missing observations must not be mistaken for successful fits."""
import math

import pytest
import yaml

from minimal_kan_bench.config import ConfigError, config_from_dict
from minimal_kan_bench.lsq import analysis as AN, peps as PE, sweep as ML
from minimal_kan_bench.tasks.base import get_task


def row(seed=1, rmse=1e-6):
    return {"seed": seed, "status": "ok", "rmse": rmse}


def node(p, rows):
    return {"P_budget": p, "status": "ok", "final": rows}


def task(selection=(101, 102), final=(1, 2)):
    cfg = config_from_dict({"name": "tiny", "task": "lsq-sweep",
                            "methods": [{"name": "lsq-ms-B", "label": "B"}],
                            "targets": ["p1"], "seeds": {"data": [1, 2], "init": [0]},
                            "task_params": {"selection_seeds": list(selection), "final_seeds": list(final)},
                            "metrics": ["rmse_test"]})
    return get_task(cfg)


@pytest.mark.parametrize("budgets", [[8, 16, 24], [8, 1536]])
def test_gapped_sweep_is_partial_and_every_missing_budget_is_recorded(budgets):
    nodes = [node(p, [row()]) for p in budgets]
    assert AN.sweep_state(nodes, 1) == "partial"
    cv, complete = AN.curves(nodes, 1)[1]
    assert [p for p, _ in cv] == ML.p_grid(1)
    assert all(e is None for p, e in cv if p not in budgets)
    result = PE.p_eps(cv, 1e-5, complete)
    assert result.has_fail
    if budgets[-1] == ML.P_MAX[1]:
        # The endpoint can reach tolerance by itself under the declared rule.
        assert result.value == ML.P_MAX[1]
    else:
        assert result.censored


def test_valid_stopped_sweep_keeps_its_prefix():
    nodes = [node(p, [row()]) for p in ML.p_grid(1)[:3]]
    assert AN.sweep_state(nodes, 1) == "stopped"
    cv, complete = AN.curves(nodes, 1)[1]
    assert [p for p, _ in cv] == ML.p_grid(1)[:3]
    assert PE.p_eps(cv, 1e-5, complete).value == 8


def test_missing_final_seed_cannot_trigger_runner_stop():
    t = task()
    c = t.cells()[0]
    history = [{"node": node(p, [row(1)])} for p in t.steps(c)[:3]]
    assert not t.stop(c, 0, history)
    for r in history:
        r["node"]["final"].append(row(2))
    assert t.stop(c, 0, history)


def test_missing_seed_is_not_removed_from_analysis():
    nodes = [node(p, [row(1)]) for p in ML.p_grid(1)[:3]]
    curves = AN.curves(nodes, 1, final_seeds=(1, 2))
    assert set(curves) == {1, 2}
    assert all(e is None for _, e in curves[2][0])
    assert PE.p_eps(curves[2][0], 1e-5, curves[2][1]).censored


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.])
def test_invalid_errors_never_count_as_success_or_unfailed_censoring(bad):
    assert not ML.counts(row(rmse=bad), 1e-5)
    assert not ML.holds_all([[row(rmse=bad)]] * 3)
    result = PE.p_eps([(8, bad), (12, bad), (16, bad)], 1e-5)
    assert result.censored and result.has_fail


@pytest.mark.parametrize("selection,final", [((1, 101), (1, 2)), ((101, 101), (1, 2)),
                                             ((101,), (1, 1)), ((), (1, 2)), ((101,), ())])
def test_selection_and_final_seeds_are_nonempty_unique_disjoint(selection, final):
    with pytest.raises(ConfigError, match="seeds"):
        task(selection, final)


@pytest.mark.parametrize("target", ["p1", "a1"])
def test_all_failed_validation_candidates_are_not_selected(monkeypatch, target):
    monkeypatch.setattr(ML, "_val", lambda *args: math.inf)
    assert ML.select("cheb", target, 16, seeds=[101]) is None


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_nonfinite_final_rmse_is_not_a_success(monkeypatch, bad):
    selected = ML.select("B", "p1", 8, seeds=[101])
    assert selected is not None
    monkeypatch.setattr(ML.A, "errors", lambda *args: {"rmse": bad, "max": bad})
    final = ML.final("p1", 8, selected, seeds=[1])
    assert len(final) == 1 and final[0]["status"] != "ok"


@pytest.mark.parametrize("nodes", [[node(8, [row()]), node(8, [row()])],
                                    [node(10, [row()])],
                                    [node(8, [row(), row()])]])
def test_malformed_grid_or_duplicate_seed_is_rejected(nodes):
    with pytest.raises(ValueError, match="invalid or duplicate"):
        AN.curves(nodes, 1)


def test_analysis_uses_planned_final_seeds_even_when_a_seed_has_no_rows(tmp_path):
    cfg = task().config
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()))
    records = [{"status": "ok", "node": dict(node(p, [row(1)]), target="p1",
                                              method="B", cls="polynomial")}
               for p in ML.p_grid(1)[:3]]
    result = AN.analyse_records(records, {"_exp_dir": str(tmp_path), "hypotheses": False})
    cell = result["cells"]["cond2_nz|p1|B|1e-05"]
    assert cell["n"] == 2 and cell["censored"] == 1 and cell["has_fail"] == 2
    assert result["state"]["p1|B"] == "partial"


def test_empty_final_node_is_a_failed_observation_not_an_analysis_crash():
    rows = [dict(node(8, []), target="p1", method="B", cls="polynomial")]
    result = AN.analyse(rows, hypotheses_flag=False, final_seeds=[1, 2])
    assert result["cells"]["cond2_nz|p1|B|1e-05"]["censored"] == 2
    assert result["cond"]["p1|B"] == [[8, None]]
