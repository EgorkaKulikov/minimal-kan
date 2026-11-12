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

from importlib.metadata import PackageNotFoundError, version as _version

try:  # single source: bench/pyproject.toml (as in minimal_kan)
    __version__ = _version("minimal-kan-bench")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "2.1.0"

from .config import (BudgetSpec, ConfigError, ExperimentConfig, MethodSpec, SeedSpec,  # noqa: F401
                     StopSpec, load_config)

__all__ = ["__version__", "ExperimentConfig", "MethodSpec", "SeedSpec", "BudgetSpec", "StopSpec",
           "ConfigError", "load_config"]
