"""Rebuild the paper’s two-layer tables from individual archived evaluations."""

import csv
import json
import math
from collections.abc import Iterable
from pathlib import Path
from statistics import quantiles

REGIMES = ("matched", "detuned")
ROTATION = (("B2", "B2-KAN"), ("common", "Common spaces"), ("independent", "Independent spaces"))
NONLINEAR = (
    ("alternating_common_output", "Common output, adaptive input"),
    ("alternating_fixed_hidden", "Independent output, polynomial input"),
    ("alternating_all", "All edges, reselect output pair"),
    ("frozen_output_budget", "All edges, fixed output pair"),
)


def _collect(
    rows: Iterable[tuple[str, str, int, float]], modes: tuple[tuple[str, str], ...]
) -> dict[tuple[str, str], dict[int, float]]:
    groups: dict[tuple[str, str], dict[int, float]] = {
        (regime, mode): {} for regime in REGIMES for mode, _ in modes
    }
    for regime, mode, seed, error in rows:
        group = groups[regime, mode]
        if seed in group or not math.isfinite(error) or error < 0:
            raise ValueError(f"Invalid or duplicate RMSE record: {regime}/{mode}/{seed}")
        group[seed] = error

    for regime in REGIMES:
        seeds = groups[regime, modes[0][0]].keys()
        for mode, _ in modes:
            group = groups[regime, mode]
            if len(group) != 10 or group.keys() != seeds:
                raise ValueError(f"Expected ten paired splits for {regime}/{mode}; got {len(group)}")
    return groups


def export(root: Path, selection: str) -> dict[str, list[list]]:
    """Return a CSV header and rows rounded as in the selected manuscript table."""
    archive = root / "experiments/adaptive-multilayer"
    if selection == "table-5":
        path = archive / "pilot/rotation_10/results.json"
        records = json.loads(path.read_text(encoding="utf-8"))["rows"]
        groups = _collect(
            ((r["target"], r["mode"], int(r["seed"]), float(r["test_rmse"])) for r in records),
            ROTATION,
        )
        modes = ROTATION
        stats = ("median", "q1", "q3")
        suffix, scale, precision = "", 1, ".3e"
    elif selection == "table-6":
        path = archive / "nonlinear/reference/results.csv"
        modes = NONLINEAR
        included = {mode for mode, _ in modes}
        with path.open(encoding="utf-8", newline="") as source:
            groups = _collect(
                (
                    (r["regime"], r["mode"], int(r["seed"]), float(r["test"]))
                    for r in csv.DictReader(source)
                    if r["rule"] == "coverage" and r["kind"] == "jump" and r["mode"] in included
                ),
                modes,
            )
        stats = ("median", "q1", "q3", "max")
        suffix, scale, precision = "_x1000", 1000, ".3f"
    else:
        raise ValueError(f"Unsupported two-layer table: {selection}")

    table = [["model", *(f"{regime}_{stat}{suffix}" for regime in REGIMES for stat in stats)]]
    for mode, label in modes:
        row = [label]
        for regime in REGIMES:
            errors = groups[regime, mode].values()
            # The inclusive method uses the same linear interpolation as NumPy's default.
            q1, median, q3 = quantiles(errors, n=4, method="inclusive")
            values = [median, q1, q3]
            if selection == "table-6":
                values.append(max(errors))
            row.extend(format(value * scale, precision) for value in values)
        table.append(row)
    return {f"{selection}.csv": table}
