"""Resume and analysis must agree on the identity of a configured job."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from minimal_kan_bench.analysis import experiment_records
from minimal_kan_bench.config import config_from_dict
from minimal_kan_bench.runner import read_records, run

CFG = {"name": "tiny", "task": "regression",
       "task_params": {"n_train": 12, "n_test": 16},
       "methods": [{"name": "mlp", "params": {"hidden": [3]}}],
       "targets": ["f_T"], "seeds": {"data": 1, "init": [1, 2], "batch": [11]},
       "budget": {"steps": 2, "check_every": 1, "batch_size": 4},
       "stop": {"metric": "train"}, "metrics": ["rmse_test"]}


def cfg(tmp_path, batch):
    d = deepcopy(CFG)
    d["seeds"]["batch"] = batch
    return config_from_dict(d, root=str(tmp_path))


def launch(c, **kw):
    return run(c, provenance=False, log=lambda _: None, **kw)


def test_changed_singleton_batch_seed_restarts_jobs(tmp_path):
    a, b = cfg(tmp_path, [11]), cfg(tmp_path, [12])
    assert launch(a)["ok"] == 2
    assert launch(b)["ok"] == 2
    rows = read_records(a.raw_path)
    assert len(rows) == 4
    assert [r["batch_seed"] for r in rows] == [11, 11, 12, 12]
    assert rows[0]["job_hash"] != rows[2]["job_hash"]
    assert launch(b)["skipped_done"] == 2


def test_analysis_does_not_mix_stale_and_current_configs(tmp_path):
    a = cfg(tmp_path, [11])
    assert launch(a)["ok"] == 2
    d = a.to_dict()
    d["budget"]["steps"] = 3
    b = config_from_dict(d, root=str(tmp_path))
    assert launch(b, limit=1)["ok"] == 1
    with pytest.warns(RuntimeWarning, match="ignored 2 raw record"):
        rows = experiment_records(b)
    assert len(rows) == 1 and rows[0]["seed"] == 1
    assert rows[0]["train"]["cap"] == 3
    assert len(read_records(a.raw_path)) == 3


def test_switching_back_to_previous_config_uses_matching_record(tmp_path):
    a = cfg(tmp_path, [11])
    assert launch(a)["ok"] == 2
    d = a.to_dict()
    d["budget"]["steps"] = 3
    b = config_from_dict(d, root=str(tmp_path))
    assert launch(b)["ok"] == 2
    assert launch(a)["jobs"] == 0
    with pytest.warns(RuntimeWarning, match="ignored 2 raw record"):
        assert {r["train"]["cap"] for r in experiment_records(a)} == {2}


def test_removing_explicit_batch_seed_restarts_jobs(tmp_path):
    a, b = cfg(tmp_path, [11]), cfg(tmp_path, None)
    assert launch(a)["ok"] == 2
    assert launch(b)["ok"] == 2
    assert [r["batch_seed"] for r in read_records(a.raw_path)] == [11, 11, 1, 2]


def test_unhashed_historical_records_keep_legacy_behavior(tmp_path):
    a = cfg(tmp_path, [11])
    assert launch(a)["ok"] == 2
    rows = read_records(a.raw_path)
    for r in rows:
        r.pop("job_hash")
    Path(a.raw_path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert launch(a)["skipped_done"] == 2
    assert experiment_records(a) == rows
