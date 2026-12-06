"""One fixed training loop; no test evaluation is available in this module."""
from __future__ import annotations

import copy
import json
import math
import time

from freeze_utils import sha, utc, write_json


def train_cell(config, cell, directory, data, make_kan):
    """Complete all steps, select by validation, and persist the chosen state."""
    import torch

    directory.mkdir(exist_ok=False)
    model = make_kan(cell["params"], config["widths"], config["n"],
                     sigma_c=config["sigma_c"])
    model.reset_parameters(torch.Generator().manual_seed(cell["seed"]))
    if hasattr(model, "reset_clip_stats"):
        model.reset_clip_stats()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != config["model_parameter_count"]:
        raise RuntimeError(f"Parameter budget mismatch: {count}")
    if any(p.dtype != torch.float64 or p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("Expected float64 CPU parameters")
    initial = torch.cat([p.detach().reshape(-1) for p in model.parameters() if p.requires_grad])
    torch.save(initial, directory / "initial-coefficients.pt")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    best_error, best_epoch, best_state = math.inf, None, None
    train_history, val_history = [], []
    started = time.perf_counter()
    with (directory / "progress.jsonl").open("x") as progress:
        for epoch in range(config["epochs"]):
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(data["x_train"]).squeeze(-1) - data["y_train"]) ** 2).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            train_history.append({"epoch": epoch, "pre_step_mse": float(loss.detach())})
            if epoch % config["check_every"] == 0 or epoch == config["epochs"] - 1:
                with torch.no_grad():
                    residual = model(data["x_val"]).squeeze(-1) - data["y_val"]
                    error = float(torch.sqrt((residual ** 2).mean()))
                if not math.isfinite(error):
                    raise FloatingPointError("Non-finite validation error")
                if error < best_error:
                    best_error, best_epoch = error, epoch
                    best_state = copy.deepcopy(model.state_dict())
                row = {"epoch": epoch, "validation_rmse": error, "utc": utc()}
                val_history.append(row)
                progress.write(json.dumps(row, allow_nan=False) + "\n")
                progress.flush()
    if best_state is None or len(train_history) != 1200 or len(val_history) != 49:
        raise RuntimeError("Incomplete fixed training budget")
    write_json(directory / "train-history.json", train_history)
    write_json(directory / "validation-history.json", val_history)
    torch.save({"state_dict": best_state, "cell": cell, "config": config,
                "selected_epoch": best_epoch}, directory / "selected-state.pt")
    # The final state is retained for audit, but is NOT evaluated on test.
    torch.save({"state_dict": model.state_dict(), "cell": cell, "epoch":1199},
               directory / "final-state-not-tested.pt")
    selection = {"cell": cell, "selected_utc": utc(), "selected_epoch": best_epoch,
                 "epochs_completed": 1200, "optimizer_steps_completed": 1200,
                 "validation_rmse": best_error, "parameter_count": count,
                 "best_at_budget_edge": best_epoch == 1199,
                 "training_seconds": time.perf_counter() - started,
                 "same_step_validation_rmse": val_history[-1]["validation_rmse"],
                 "checkpoint_sha256": sha(directory / "selected-state.pt"),
                 "validation_history_sha256": sha(directory / "validation-history.json"),
                 "train_history_sha256": sha(directory / "train-history.json"),
                 "test_evaluations_so_far": 0}
    write_json(directory / "selection-before-test.json", selection)
    return selection
