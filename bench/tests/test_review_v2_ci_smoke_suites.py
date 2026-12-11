"""Smoke test of the computational code of every suite (run in CI; review v2 TS-1, TS-6).

``mkbench verify`` re-runs only the analysis on the stored records, and the resample tests are
``reference_platform``; so in CI nothing else would call the code that computes a cell. Here one small job
of one experiment per suite runs through the public path ``runner.run`` into a temporary file:

* a record is written with status ``ok``;
* every number in its ``metrics`` is finite (nan / inf are not accepted as a result of a smoke cell);
* a second run of the same job in the same process gives the same metrics (determinism for a fixed seed).

No comparison with the stored numbers (those are platform-dependent in the last bits). Not covered:
``forecasting_e`` (needs the third-party Time-Series-Library, tools/setup_tslib.sh) and ``timing_e``
(its plans hold no computable jobs: the timing experiments read stored measurements; their analysis runs in
``mkbench verify``). The whole module takes about 30 s on the reference machine.
"""
from dataclasses import replace
import math
import os
import re

import pytest

from minimal_kan_bench import load_config
from minimal_kan_bench.runner import read_records, run
from minimal_kan_bench.tasks.base import get_task

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments")

# suite -> (experiment, index of the job in task.jobs(), rerun for determinism); the cheapest jobs found
# by timing the plans (edge_structure_e: every job trains a [2,2,1] KAN for ~10 s, run once)
CASES = {
    "approx_e": ("lsq-accuracy-ceiling", 0, True),
    "baselines_e": ("equal-budget-baselines", 1, True),
    "continual_e": ("continual-drift", 8, True),
    "edge_structure_e": ("target-structure-in-edges", 30, False),
    "kan2_compare_e.ec": ("edge-training-stability", 3, True),
    "kan2_compare_e.ec1": ("coefficients-to-tolerance", 0, True),
    "kan2_compare_e.ex": ("rbf-width-and-damped-harmonic", 1, True),
    "layers_e": ("direct-vs-gradient", 0, True),
    "ode_e": ("ode-boundary-layer", 0, True),
    "pde_e": ("pde-separable-sums", 42, True),
    "qi_e": ("qi-nodal-parametrisation", 0, True),
    "shape_e": ("shape-form-recovery", 0, True),
    "synthetic_tml": ("trained-edge-structure", 0, True),
    "training_e": ("shape-estimation", 0, True),
    "lsq_sweep": ("param-efficiency", 0, True),
}


def _numbers(x, path="metrics"):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return
    if isinstance(x, (int, float)):
        yield path, float(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _numbers(v, f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _numbers(v, f"{path}[{i}]")


def _run_one(cfg, cell, seed, out):
    run(cfg, workers=1, resume=False, out_path=out, provenance=False,
        select=lambda c, s: c.key == cell.key and s == seed, limit=1, log=lambda m: None)
    recs = read_records(out)
    assert len(recs) >= 1, "no record written"
    return recs


@pytest.mark.parametrize("suite", sorted(CASES))
def test_suite_cell_runs(suite, tmp_path):
    name, idx, rerun = CASES[suite]
    cfg = load_config(os.path.join(ROOT, name))
    cell, seed = list(get_task(cfg).jobs())[idx]
    if suite == "continual_e":
        # This one-cell smoke test uses the archived selection, not the full selection sweep.
        cfg = replace(cfg, task_params=dict(cfg.task_params, stages=["main"]))
    first = _run_one(cfg, cell, seed, str(tmp_path / "a.jsonl"))
    for r in first:
        assert r["status"] == "ok", (suite, r.get("error"))
        nums = list(_numbers(r.get("metrics", {})))
        assert nums, (suite, "no numeric metrics")
        bad = [p for p, v in nums if not math.isfinite(v)]
        assert not bad, (suite, bad[:5])
    if rerun:
        second = _run_one(cfg, cell, seed, str(tmp_path / "b.jsonl"))
        a, b = _deterministic(first), _deterministic(second)
        diff = sorted(set(a.items()) ^ set(b.items()))
        assert a and not diff, (suite, diff[:6])


# wall-clock measurements inside metrics (t, t_sec, sec_median, s_per_epoch, time_*, ...) legitimately differ
# between runs
_CLOCK = re.compile(r"(^|[._\[])(t|t_sec|sec|secs|seconds|sec_\w+|s_per_\w+|time\w*|\w*_time|wall\w*|t_\w+)"
                    r"($|[.\]])")


def _deterministic(recs):
    return {f"{i}:{p}": v for i, r in enumerate(recs) for p, v in _numbers(r.get("metrics", {}))
            if not _CLOCK.search(p)}
