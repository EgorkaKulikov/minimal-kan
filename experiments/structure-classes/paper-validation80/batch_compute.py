"""Two phases: freeze every selected checkpoint, then open the reserved test."""
from __future__ import annotations

import sys
from pathlib import Path

from freeze_utils import guard, sha, utc, write_json
from train_cell import train_cell


def cells(config):
    """Fixed balanced order; no sorting by observed error or runtime."""
    return [{"index": i, "seed": seed, "target": target,
             "variant": variant["id"], "params": variant["params"]}
            for i, (seed, target, variant) in enumerate(
                (s, t, v) for s in config["init_seeds"] for t in config["targets"]
                for v in config["variants"])]


def compute(config, out):
    import numpy as np
    import torch

    root = Path(config["source_repo"])
    sys.path[:0] = [str(root / "src"), str(root / "bench/src")]
    from minimal_kan_bench.suites.approx_e import _targets as T
    from minimal_kan_bench.suites.approx_e._md_fit import make_kan
    from evaluate_batch import evaluate

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    points_generator = torch.Generator().manual_seed(config["data_seed"])
    original_train = torch.rand(config["n_train"], 2, generator=points_generator, dtype=torch.float64)
    original_test = torch.rand(config["n_test"], 2, generator=points_generator, dtype=torch.float64)
    original_val = torch.rand(config["n_val"], 2, generator=points_generator, dtype=torch.float64)
    x_train, x_test, x_val = [2*x - 1 for x in (original_train, original_test, original_val)]
    np.savez(out / "points-before-training.npz", x_train=x_train.numpy(), x_val=x_val.numpy(),
             x_test_reserved=x_test.numpy(), x_train_original=original_train.numpy(),
             x_val_original=original_val.numpy(), x_test_original=original_test.numpy())
    targets, data = {}, {}
    for name in config["targets"]:
        structure, matched = T.META_MD[name]
        target = T.ETarget(name, T.SPECS_MD[name], norm="e56", structure=structure, matched=matched)
        targets[name] = target
        data[name] = {"x_train":x_train, "x_val":x_val,
                      "y_train":target(original_train), "y_val":target(original_val)}
        np.savez(out / f"targets-before-training-{name}.npz",
                 y_train=data[name]["y_train"].numpy(), y_val=data[name]["y_val"].numpy())
    (out / "cells").mkdir(exist_ok=False)
    schedule = cells(config)
    if len(schedule) != 80:
        raise RuntimeError("Expected exactly 80 freshly trained cells")
    selections = []
    for cell in schedule:
        guard(config, out)
        directory = out / "cells" / f'{cell["index"]:02d}-{cell["target"]}-{cell["variant"]}-s{cell["seed"]}'
        row = train_cell(config, cell, directory, data[cell["target"]], make_kan)
        row["directory"] = str(directory.relative_to(out))
        row["selection_manifest_sha256"] = sha(directory / "selection-before-test.json")
        selections.append(row)
        print(f'TRAINED {len(selections)}/80 {cell["target"]} {cell["variant"]} seed={cell["seed"]}', flush=True)
    # Global sealing precedes every test target and model evaluation.
    seal = {"sealed_utc": utc(), "cells": selections,
            "points_sha256":sha(out / "points-before-training.npz"),
            "frozen_sha256":sha(out / "frozen.json"), "test_evaluations_so_far":0}
    write_json(out / "all-selected-before-test.json", seal)
    guard(config, out)
    evaluate(config, out, seal, targets, original_test, x_test, make_kan)
