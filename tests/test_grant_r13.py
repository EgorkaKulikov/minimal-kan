"""Tests of protocol T-ML-12 r13 (p13): the driver uses the stable T/H frames (commit c777ff5) unconditionally."""
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from grant_bench import edges12 as E, edges12_stable as ES  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCR = os.path.join(ROOT, "experiments", "grant_kan", "T-ML-12", "scripts")


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_r13", os.path.join(SCR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_enable_stable_switches_edges12():
    RUN = _load("run_tml12")
    ES.use_stable_ms(False)
    try:
        assert RUN._enable_stable() == "stable-c777ff5"
        assert ES.stable_ms_enabled()
        s = E.spec("ms", 386, family="T", gamma=1.6)          # gamma h ~ 0.008: old frame defective
        t = np.linspace(-1, 1, 501)
        F = E.features(s, t)
        assert np.max(np.abs(F.sum(1) - 1.0)) < 5e-15
        assert np.array_equal(F, ES.features(s, t))
    finally:
        ES.use_stable_ms(False)


def test_task_rows_record_stable_frames(tmp_path, monkeypatch):
    RUN = _load("run_tml12")
    ES.use_stable_ms(False)
    seen = {}

    def fake_select(method, name, P):
        seen["stable"] = ES.stable_ms_enabled()
        return None

    monkeypatch.setattr(RUN.ML, "select", fake_select)
    out = tmp_path / "x.jsonl"
    try:
        RUN.task(("g_mid", "phi_hat", str(out), 0, []))
    finally:
        ES.use_stable_ms(False)
    assert seen["stable"] is True                              # frames switched before any fit in the worker
    rows = [json.loads(line) for line in open(out)]
    assert rows and all(r["ms_frames"] == "stable-c777ff5" for r in rows)
    assert all("r13" in r["protocol"] for r in rows)


def test_default_pilot_file_is_r13():
    src = open(os.path.join(SCR, "run_tml12.py")).read()
    assert '"pilot": "pilot-r13"' in src
    assert 'pilot-r12"}' not in src
