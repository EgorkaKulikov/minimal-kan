"""Require execution of the regression modules in the full-dependency CI job."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

# Portable cases collected before the refactor. Add new regression modules here.
# Counts are floors, not a cap; pytest still discovers every test automatically.
REQUIRED = {
    "tests/bench_pkg/test_continual_integrity.py": 17,
    "tests/bench_pkg/test_equal_budget_integrity.py": 22,
    "tests/bench_pkg/test_exact_solution_metrics.py": 22,
    "tests/bench_pkg/test_forecasting_integrity.py": 26,
    "tests/bench_pkg/test_lsq_sweep_integrity.py": 23,
    "tests/bench_pkg/test_metric_shape_contract.py": 10,
    "tests/bench_pkg/test_runner_config_identity.py": 5,
    "tests/bench_pkg/test_shape_search_validity.py": 20,
    "tests/bench_pkg/test_stats_confidence_contract.py": 13,
    "tests/bench_pkg/test_timing_comparison_integrity.py": 12,
    "tests/bench_pkg/test_training_stop_contract.py": 14,
    "tests/library/baselines/test_chebyshev_endpoint_gradients.py": 10,
    "tests/library/baselines/test_per_input_base_clamp.py": 4,
    "tests/library/basis/test_grid_precision.py": 11,
    "tests/library/basis/test_grid_refactor_contracts.py": 19,
    "tests/library/basis/test_wronskian_log_range.py": 5,
    "tests/library/fit/test_fit_refactor_contracts.py": 11,
    "tests/library/fit/test_lsq_extreme_scaling.py": 5,
    "tests/library/fit/test_refine_nested_precision.py": 5,
    "tests/library/fit/test_relative_metric_alignment.py": 8,
    "tests/library/nn/test_kanlinear_refine_state.py": 5,
    "tests/library/nn/test_kanlinear_zero_and_cast.py": 11,
    "tests/library/nn/test_nn_refactor_contracts.py": 18,
    "tests/library/nn/test_qi_cache_state.py": 12,
    "tests/library/nn/test_qi_inference_mode.py": 8,
    "tests/library/test_deep_regression_contracts.py": 72,
    "tests/library/test_generated_properties.py": 48,
    "tests/library/test_public_regression_contracts.py": 36,
    "tests/library/test_scaled_domain_invariants.py": 40,
    "tests/test_ci_test_audit.py": 6,
    "tests/test_refactor_contract.py": 25,
}


def audit(report, required=REQUIRED):
    """Read pytest xunit1 XML; every protected case must pass, including adapters."""
    passed, seen, problems = Counter(), set(), []
    for case in ET.parse(report).iter("testcase"):
        path = case.get("file", "").replace("\\", "/")
        if not path:
            raise ValueError("JUnit file attribute missing; use junit_family=xunit1")
        if path not in required:
            continue
        key = (path, case.get("classname"), case.get("name"))
        if key in seen:
            problems.append(f"duplicate testcase {key}")
            continue
        seen.add(key)
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
            problems.append(f"not passed: {path}::{case.get('name')}")
        else:
            passed[path] += 1
    for path, minimum in required.items():
        print(f"{path}: {passed[path]}/{minimum} required passes")
        if passed[path] < minimum:
            problems.append(f"{path}: {passed[path]} passes < required {minimum}")
    if problems:
        raise ValueError("Regression test audit failed:\n" + "\n".join(problems))
    print(f"Regression test audit: {sum(passed.values())} passed in {len(required)} protected modules")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    audit(parser.parse_args().report)
