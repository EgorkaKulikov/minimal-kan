"""Review v2 fixes of the runner: truncated JSONL (BG-01), resume key with the job hash (BG-02)."""
import errno
import json
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from minimal_kan_bench import load_config, runner
from minimal_kan_bench.runner import done_keys, job_hash, read_records, run

CFG = {"name": "tiny", "task": "regression",
       "task_params": {"n_train": 40, "n_test": 40, "n_val": 20},
       "methods": [{"name": "minimal-kan", "label": "T", "params": {"family": "T", "n": 4}}],
       "targets": ["f_T"], "seeds": {"data": 5, "init": [1, 2]},
       "budget": {"steps": 10, "check_every": 5}, "stop": {"metric": "val", "tol": 1e-12},
       "metrics": ["rmse_test"]}


def _cfg(tmp_path, cfg=CFG):
    d = tmp_path / "exp"
    d.mkdir(exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    return load_config(d)


def _quiet(_):
    pass


def _cells(cfg):
    from minimal_kan_bench.tasks.base import get_task
    return get_task(cfg).cells()


def test_truncated_last_line_is_skipped_with_warning(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"a": 1}) + "\n" + '{"b": 2, "c"')
    with pytest.warns(RuntimeWarning, match="truncated"):
        assert read_records(str(p)) == [{"a": 1}]


def test_invalid_line_in_the_middle_names_the_line(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"a": 1}) + "\n{bad\n" + json.dumps({"b": 2}) + "\n")
    with pytest.raises(ValueError, match=r"r\.jsonl:2"):
        read_records(str(p))


def test_resume_after_a_killed_writer(tmp_path):
    cfg = _cfg(tmp_path)
    run(cfg, limit=1, provenance=False, log=_quiet)
    raw = cfg.raw_path
    with open(raw, encoding="utf-8") as fh:
        line = fh.read()
    with open(raw, "w", encoding="utf-8") as fh:      # second job killed mid-line
        fh.write(line + line[: len(line) // 2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = run(cfg, provenance=False, log=_quiet)
        assert s["skipped_done"] == 1 and s["jobs"] == 1 and s["errors"] == 0
        recs = read_records(raw)
    assert len(recs) == 2 and sorted(r["seed"] for r in recs) == [1, 2]
    with open(raw, encoding="utf-8") as fh:
        assert all(json.loads(ln) for ln in fh)       # no glued line left


def test_parallel_sweeps_resume_with_a_truncated_tail(tmp_path, monkeypatch):
    exp = Path(__file__).resolve().parents[2] / "experiments" / "direct-vs-gradient"
    cfg = load_config(exp)
    raw = tmp_path / "runs.jsonl"
    opts = dict(out_path=str(raw), provenance=False, log=_quiet, select=lambda c, s: c.method == "direct")
    assert run(cfg, limit=1, **opts)["ok"] == 1
    saved = raw.read_bytes()
    raw.write_bytes(saved + saved[: len(saved) // 2])

    repairs, appends = [], []
    repair_tail, append = runner.repair_tail, runner._append

    def repair_once(path):
        repairs.append(path)
        repair_tail(path)

    def append_in_parent(path, row, *, repair):
        appends.append(repair)
        append(path, row, repair=repair)

    monkeypatch.setattr(runner, "repair_tail", repair_once)
    monkeypatch.setattr(runner, "_append", append_in_parent)
    with pytest.warns(RuntimeWarning, match="truncated last line") as warning_log:
        summary = run(cfg, workers=2, limit=2, **opts)
    assert any("dropped" in str(w.message) for w in warning_log)
    assert repairs == [str(raw)] and appends == [False, False]
    assert (summary["skipped_done"], summary["ok"], summary["errors"]) == (1, 2, 0)
    assert raw.read_bytes().splitlines()[0] == saved.rstrip(b"\n")
    rows = read_records(str(raw))
    assert len(rows) == len({(r["cell"], r["seed"], r["step"]) for r in rows}) == 3


def test_edited_parameters_are_not_counted_as_done(tmp_path):
    cfg = _cfg(tmp_path)
    run(cfg, provenance=False, log=_quiet)
    rec = read_records(cfg.raw_path)[0]
    assert rec["job_hash"] == job_hash(cfg, _cells(cfg)[0])
    edited = json.loads(json.dumps(CFG))
    edited["methods"][0]["params"]["n"] = 6
    cfg2 = _cfg(tmp_path, edited)
    s = run(cfg2, provenance=False, log=_quiet)
    assert s["jobs"] == 2 and s["skipped_done"] == 0
    assert run(cfg2, provenance=False, log=_quiet)["jobs"] == 0


def test_records_without_hash_match_by_cell_and_seed(tmp_path):
    cfg = _cfg(tmp_path)
    run(cfg, provenance=False, log=_quiet)
    recs = read_records(cfg.raw_path)
    for r in recs:
        r.pop("job_hash")
    with open(cfg.raw_path, "w", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in recs))
    assert done_keys(cfg.raw_path) == {"T|f_T#1", "T|f_T#2"}
    assert run(cfg, provenance=False, log=_quiet)["jobs"] == 0


def test_second_run_cannot_touch_a_locked_journal(tmp_path):
    cfg = _cfg(tmp_path)
    raw = Path(cfg.raw_path)
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b'{"cut":')
    # Pytest's checkout import path is not inherited by a new interpreter.
    bench_src = Path(__file__).resolve().parents[1] / "src"
    script = """
import sys
sys.path.insert(0, sys.argv[2])
from minimal_kan_bench.common.jsonl import journal_lock
with journal_lock(sys.argv[1]):
    print('ready', flush=True)
    sys.stdin.read()
"""
    with subprocess.Popen([sys.executable, "-c", script, str(raw), str(bench_src)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as holder:
        try:
            assert holder.stdout.readline().strip() == "ready"
            with pytest.raises(RuntimeError, match="another run is using this journal"):
                run(cfg, provenance=False, log=_quiet)
            assert raw.read_bytes() == b'{"cut":'
            assert not list(raw.parent.glob("*.execution-*.json"))
        finally:
            holder.communicate(timeout=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert run(cfg, provenance=False, log=_quiet)["ok"] == 2


def test_parallel_sweeps_stop_scheduling_if_the_writer_fails(tmp_path, monkeypatch):
    started = []

    def sweep(job, *, emit):
        started.append(job)
        for _ in range(20):
            emit({"job": job})
        return []

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "test write failure")

    monkeypatch.setattr(runner, "ProcessPoolExecutor",
                        lambda max_workers, mp_context: ThreadPoolExecutor(max_workers))
    monkeypatch.setattr(runner, "_sweep_worker", sweep)
    monkeypatch.setattr(runner, "_append", fail)
    with pytest.raises(OSError, match="test write failure") as err:
        list(runner._parallel_sweeps(range(12), str(tmp_path / "runs.jsonl"), 2))
    assert err.value.errno == errno.ENOSPC
    assert 1 <= len(started) <= 2


def _sweep_with_long_step(marker, *, emit):
    from time import sleep

    emit({"step": 0})
    sleep(5)
    Path(marker).touch()
    return []


def test_writer_failure_terminates_an_inflight_sweep(tmp_path, monkeypatch):
    marker = tmp_path / "step-finished"

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "test write failure")

    monkeypatch.setattr(runner, "_sweep_worker", _sweep_with_long_step)
    monkeypatch.setattr(runner, "_append", fail)
    with pytest.raises(OSError, match="test write failure"):
        list(runner._parallel_sweeps([str(marker)], str(tmp_path / "runs.jsonl"), 2))
    assert not marker.exists()
