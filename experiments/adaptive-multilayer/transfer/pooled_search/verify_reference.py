"""Verify the distributed pooled confirmation reference without retraining.

Checks archive identity, complete seed/mode/refit coverage, consistency of all
primary states, the published per-split RMSE table, and recorded audit/cost
counts. This is a reference integrity check, not a new numerical audit.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

ARCHIVE_SHA256 = "dffeedfae9ed74aa698610bcae5c5a0f0bdabe0d62fc00ea6218be4c7f8a203a"
TARGETS = ("ridge_mix", "rational_product", "localized", "cross_chirp")
PRIMARY = {
    "common": "alternating_common_output",
    "polynomial": "alternating_fixed_hidden",
    "original": "alternating_all",
    "frozen": "frozen_output_budget",
    "pooled": "pooled_all",
}
MODES = set(PRIMARY.values()) | {
    "B2", "adaptive_all", "adaptive_common_output", "common", "common_budget",
    "fixed_hidden_budget", "independent", "pooled_hidden",
}
REFITS = {("base", "base"), ("coverage", "jump"), ("coverage", "ridge"),
          ("validation", "jump"), ("validation", "ridge")}
SPACES = ("B", "T2", "T4", "H1", "H3")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_map(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"Duplicate record: {k}")
        result[k] = row
    return result


def verify(archive, published):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    require(digest == ARCHIVE_SHA256, "Reference archive SHA-256 mismatch")
    plan = {540001 + 1000*i + j: name for i, name in enumerate(TARGETS) for j in range(10)}
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "Corrupt ZIP member")
        def read_json(name):
            return json.loads(z.read(name))
        rows = list(csv.DictReader(io.StringIO(z.read("results.csv").decode())))
        indexed = unique_map(rows, lambda r: (int(r["seed"]), r["mode"], r["rule"], r["kind"]))
        expected = {(s, mode, rule, kind) for s in plan for mode in MODES for rule, kind in REFITS}
        require(indexed.keys() == expected, "Missing or unexpected evaluation records")
        for (seed, _, _, _), row in indexed.items():
            require(row["regime"] == plan[seed] and int(row["clip"]) == 0, "Invalid target or clipping")
            require(all(math.isfinite(float(row[k])) and float(row[k]) >= 0
                        for k in ("test", "train", "val", "grid_rmse", "grid_max_abs", "max_abs_error")),
                    "Invalid error metric")
        states = unique_map((json.loads(line) for line in z.read("primary_selected.jsonl").splitlines()),
                            lambda r: (r["seed"], r["mode"]))
        expected_primary = {(s, m) for s in plan for m in PRIMARY.values()}
        require(states.keys() == expected_primary, "Incomplete primary states")
        for (s, mode), state in states.items():
            row = indexed[s, mode, "coverage", "jump"]
            require(state["regime"] == plan[s] and len(state["h"]) == 48 and len(state["c"]) == 24,
                    "Invalid primary state dimensions")
            require(all(math.isfinite(v) for v in state["h"] + state["c"]), "Nonfinite coefficients")
            require(len(state["spaces"]) == 4 and len(state["pair"]) == 2 and
                    all(0 <= i < len(SPACES) for i in state["spaces"] + state["pair"]),
                    "Invalid spaces")
            require(row["hidden_spaces"] == "/".join(SPACES[i] for i in state["spaces"]) and
                    row["output_spaces"] == "/".join(SPACES[i] for i in state["pair"]) and
                    all(float(row[k]) == state[k] for k in ("weight", "train", "val", "score")),
                    "Primary state and metrics disagree")
        with published.open(newline="") as f:
            wide = unique_map(csv.DictReader(f), lambda r: int(r["seed"]))
        require(wide.keys() == plan.keys(), "Incomplete published RMSE table")
        for s, r in wide.items():
            for col, mode in PRIMARY.items():
                require(float(r[col]) == float(indexed[s, mode, "coverage", "jump"]["test"]),
                        f"Published RMSE mismatch: {s}/{mode}")
        audit = read_json("audit_summary.json")
        base, cov = audit["base"], audit["coverage"]
        require(base["complete"] and cov["complete"] and base["candidate_count"] == 8560
                and base["screen_count"] == 15000 and cov["score_candidates_checked"] == 8320,
                "Audit counts disagree")
        costs = unique_map(read_json("costs.json"), lambda r: (r["seed"], r["mode"]))
        require(costs.keys() == expected_primary and all(r["fit_count"] == 66 for r in costs.values()),
                "Incomplete or invalid model budgets")
        unique_costs = unique_map(read_json("actual_unique_fit_counts.json"), lambda r: r["seed"])
        require(unique_costs.keys() == plan.keys() and all(r["total_fits"] == 214 for r in unique_costs.values()),
                "Incomplete unique-fit budgets")
        totals = {col: sum(costs[s, mode]["nfev"] for s in plan) for col, mode in PRIMARY.items()}
        require(totals["pooled"] == 149714 and totals["original"] == 141975, "Reported costs disagree")
    return {"archive_sha256": digest, "splits": len(plan), "evaluation_records": len(rows),
            "primary_states": len(states), "published_rmse_values": len(wide)*len(PRIMARY),
            "nfev": totals, "passed": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--published", type=Path, default=Path(__file__).resolve().parent /
                   "reference/confirm/primary_test_rmse.csv")
    a = p.parse_args()
    print(json.dumps(verify(a.archive, a.published), indent=2))


if __name__ == "__main__":
    main()
