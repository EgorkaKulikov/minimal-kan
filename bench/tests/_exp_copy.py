"""Shared helpers of the experiment tests: paths inside ``experiments/<name>`` and a scratch copy for analyse.

Every experiment keeps its stored raw data in ``experiments/<name>/results/raw`` (phase 5 S1); files shared by
several experiments live with one owner and are referenced as ``../<owner>/results/raw/...``.  Reference
outputs that are not produced by the experiment itself (former summaries kept for criterion 1) live in
``experiments/<name>/results/reference`` with their sha256 in ``reference/SHA256``.

``copy_experiment`` builds ``<tmp>/experiments/<name>`` with the experiment files, an empty ``results/`` whose
``raw`` (and ``reference``) are symlinks to the repository, and sibling symlinks to the other experiments, so
the relative paths of config.yaml resolve without rewriting the config.  The regenerated ``analysis.json`` and
``tables/`` land in the scratch ``results/``; the stored ones in the repository are untouched.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from minimal_kan_bench.cli import main as mkbench

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
_LINKED = ("raw", "reference")


def exp_dir(name: str) -> Path:
    return EXPERIMENTS / name


def results(name: str, *parts: str) -> str:
    return str(EXPERIMENTS.joinpath(name, "results", *parts))


def raw(name: str, *parts: str) -> str:
    return results(name, "raw", *parts)


def reference(name: str, *parts: str) -> str:
    return results(name, "reference", *parts)


def tables(name: str) -> str:
    return results(name, "tables")


def copy_experiment(name: str, tmp_path) -> Path:
    """Scratch copy of ``experiments/<name>`` for ``mkbench analyse`` (see the module docstring)."""
    base = Path(tmp_path) / "experiments"
    base.mkdir(parents=True, exist_ok=True)
    src, out = exp_dir(name), base / name
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("results"))
    res = out / "results"
    res.mkdir()
    for sub in _LINKED:
        if (src / "results" / sub).is_dir():
            (res / sub).symlink_to(src / "results" / sub, target_is_directory=True)
    timing_plan = src / "results" / "plan-p4.json"
    if timing_plan.is_file():
        (res / timing_plan.name).symlink_to(timing_plan)
    for other in EXPERIMENTS.iterdir():
        if other.is_dir() and other.name != name and not (base / other.name).exists():
            (base / other.name).symlink_to(other, target_is_directory=True)
    if (ROOT / "third_party").is_dir() and not (Path(tmp_path) / "third_party").exists():
        (Path(tmp_path) / "third_party").symlink_to(ROOT / "third_party", target_is_directory=True)
    return out


def analyse_copy(name: str, tmp_path):
    """Run ``mkbench analyse`` on a scratch copy; return (copy dir, regenerated analysis dict)."""
    out = copy_experiment(name, tmp_path)
    assert mkbench(["analyse", str(out)]) == 0
    return out, json.loads((out / "results" / "analysis.json").read_text())


def stored_analysis(name: str):
    with open(results(name, "analysis.json")) as fh:
        return json.load(fh)


def body(path) -> str:
    """Text without a leading ``% GENERATED`` line (the header the bench writes into tables)."""
    text = Path(path).read_text(encoding="utf-8")
    first, _, rest = text.partition("\n")
    return rest if first.startswith("% GENERATED") else text


def _relative(p: str) -> str:
    return os.path.relpath(p, ROOT)
