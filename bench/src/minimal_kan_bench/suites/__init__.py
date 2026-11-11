"""Experiment suites: task types, methods and targets contributed by migrated experiments.

Every module in this package is imported by ``registry._load_builtins`` *before* the interface-only
task stubs, so a suite may implement a stubbed task type (``forecasting``, ``ode``, ``timing``,
``continual``) by registering it under that name. One module per experiment family; a suite
imports only ``minimal_kan`` and ``minimal_kan_bench`` (never another suite or ``experiments/``).
"""
