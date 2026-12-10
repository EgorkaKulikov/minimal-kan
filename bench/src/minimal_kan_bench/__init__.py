"""minimal_kan_bench -- the experiment base of minimal-kan.

Dependency direction: ``minimal_kan`` (library) <- ``minimal_kan_bench`` <- ``experiments/``.
Experiments declare *what* to run (config.yaml, analysis.yaml); the training loop, the rival
methods, the statistics, the tables and the provenance live here in one copy.

Modules:
  config    -- experiment schema (dataclasses + YAML) and validation
  registry  -- methods, targets, metrics and task types by string name
  tasks     -- task types (``regression`` implemented; others are interfaces)
  training  -- the single training loop (Adam / L-BFGS, budgets, stop rules, report point)
  runner    -- cells x seeds, process pool, resume, JSONL records, provenance
  stats     -- sign test, median CI, outcome rule, power, P(A > B), Holm
  tables    -- LaTeX / Markdown tables from analysis.json
  cli       -- the ``mkbench`` command
"""
from __future__ import annotations

import tomllib
from pathlib import Path

_CHECKOUT_ROOT = Path(__file__).resolve().parents[3]
with (_CHECKOUT_ROOT / "pyproject.toml").open("rb") as _metadata:
    __version__ = tomllib.load(_metadata)["project"]["version"]

from .config import (BudgetSpec, ConfigError, ExperimentConfig, MethodSpec, SeedSpec,  # noqa: F401
                     StopSpec, load_config)

__all__ = ["__version__", "ExperimentConfig", "MethodSpec", "SeedSpec", "BudgetSpec", "StopSpec",
           "ConfigError", "load_config"]
