"""Experiment suites: task types, methods and targets contributed by migrated experiments.

Every module in this package is imported by ``registry._load_builtins`` *before* the interface-only
task stubs, so a suite may implement a stubbed task type (``forecasting``, ``ode``, ``timing``,
``continual``) by registering it under that name. One module per experiment family. A suite
imports ``minimal_kan``, the bench core ``minimal_kan_bench`` and the shared numerical blocks
``minimal_kan_bench.common``; never another suite and never ``experiments/``. Code needed by two suites
moves to ``common`` (checked by ``tests/bench_pkg/test_suite_imports.py``).
"""
