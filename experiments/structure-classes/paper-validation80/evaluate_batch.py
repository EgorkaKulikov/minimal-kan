"""One final evaluation of every globally frozen selected model, then description."""
from __future__ import annotations

import math

from freeze_utils import read_json, sha, utc, write_json


def describe(values):
    import numpy as np
    q25, q75 = np.quantile(values, [0.25, 0.75], method="linear")
    return {"count": len(values), "median": float(np.median(values)),
            "q25":float(q25), "q75":float(q75), "iqr":float(q75-q25),
            "min":float(min(values)), "max":float(max(values))}


def evaluate(config, out, seal, targets, original_test, x_test, make_kan):
    import numpy as np
    import torch

    seal_path = out / "all-selected-before-test.json"
    seal_hash = sha(seal_path)
    if len(seal["cells"]) != config["expected_cells"] or seal["test_evaluations_so_far"] != 0:
        raise RuntimeError("Complete sealed training phase required before test")
    # The analytic test targets are first evaluated only after all choices are sealed.
    y_tests = {name: target(original_test) for name, target in targets.items()}
    for name, y in y_tests.items():
        np.savez(out / f"test-target-{name}.npz", x_test_original=original_test.numpy(),
                 y_test=y.numpy(), scale=targets[name].scale)
    results = []
    for selection in seal["cells"]:
        cell = selection["cell"]
        directory = out / selection["directory"]
        checkpoint = directory / "selected-state.pt"
        if sha(checkpoint) != selection["checkpoint_sha256"]:
            raise RuntimeError("Selected weights changed before test")
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["config"] != config or state["cell"] != cell:
            raise RuntimeError("Checkpoint metadata mismatch")
        model = make_kan(cell["params"], config["widths"], config["n"], sigma_c=config["sigma_c"])
        model.load_state_dict(state["state_dict"], strict=True)
        test_started = utc()
        with torch.no_grad():
            prediction = model(x_test).squeeze(-1)
        y = y_tests[cell["target"]]
        residual = prediction - y
        rmse = float(torch.sqrt((residual**2).mean()))
        linf = float(residual.abs().max())
        if not math.isfinite(rmse) or not math.isfinite(linf):
            raise FloatingPointError("Non-finite test metric")
        np.savez(directory / "test-once.npz", prediction=prediction.numpy(), residual=residual.numpy())
        result = {"cell":cell, "test_started_utc":test_started, "test_completed_utc":utc(),
                  "test_evaluations":1, "test_rmse":rmse, "test_linf":linf,
                  "validation_rmse":selection["validation_rmse"],
                  "same_step_validation_rmse":selection["same_step_validation_rmse"],
                  "selected_epoch":selection["selected_epoch"],
                  "best_at_budget_edge":selection["best_at_budget_edge"],
                  "n_parameters":selection["parameter_count"],
                  "checkpoint_sha256":sha(checkpoint),
                  "test_arrays_sha256":sha(directory / "test-once.npz"), "seal_sha256":seal_hash}
        write_json(directory / "result.json", result)
        results.append(result)
    if sha(seal_path) != seal_hash:
        raise RuntimeError("Global selections changed during evaluation")
    groups = []
    for target in config["targets"]:
        for variant in config["variants"]:
            rows = [r for r in results if r["cell"]["target"] == target
                    and r["cell"]["variant"] == variant["id"]]
            if [r["cell"]["seed"] for r in rows] != config["init_seeds"]:
                raise RuntimeError("An incomplete seed group is not an accepted ten-seed summary")
            groups.append({"target":target, "variant":variant["id"], "n":config["n"],
                           "test_rmse":describe([r["test_rmse"] for r in rows]),
                           "test_linf":describe([r["test_linf"] for r in rows]),
                           "same_step_validation_rmse":describe([r["same_step_validation_rmse"] for r in rows]),
                           "budget_edge_seeds":[r["cell"]["seed"] for r in rows if r["best_at_budget_edge"]]})
    write_json(out / "result.json", {"complete":True, "status":"RAW_UNVALIDATED",
               "rows":results, "groups":groups, "test_evaluations":len(results),
               "seal_sha256":seal_hash, "inferential_verdict":None,
               "interpretation":"Descriptive fixed-procedure results only; edge-budget cells do not establish convergence or superiority."})
