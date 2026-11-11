"""Golden fixtures of the former harness code (tests/bench_pkg/data/golden; see
tests/library/data/golden/README.md and make_golden.py there).

``load(name)`` returns ``(arrays, values)``: ``arrays[key]`` is a ``torch.Tensor`` from ``<name>.npz``,
``values[key]`` a JSON value from ``<name>.json``.  The fixtures were produced from the former
experiments/paper-ml/common (gk_harness, gk_targets, common, common_e347, common_e56), E16 run script,
minimal_kan.core.targets and minimal_kan.bench.grant_bench at the commit recorded in each JSON file.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

DIR = Path(os.environ.get("MK_GOLDEN_BENCH_DIR") or Path(__file__).resolve().parent / "data" / "golden")


class _Arrays:
    def __init__(self, npz):
        self._npz = npz

    def __getitem__(self, key: str) -> torch.Tensor:
        return torch.from_numpy(np.array(self._npz[key]))

    def np(self, key: str) -> np.ndarray:
        return np.array(self._npz[key])


@lru_cache(maxsize=None)
def load(name: str):
    arrays = _Arrays(np.load(DIR / f"{name}.npz"))
    values = json.loads((DIR / f"{name}.json").read_text())["values"]
    return arrays, values


def nan_eq(a, b) -> bool:
    """Equality of JSON-like values where the fixture stores nan as the string 'nan'."""
    if isinstance(b, str) and b == "nan":
        return isinstance(a, float) and a != a
    if isinstance(a, dict):
        return isinstance(b, dict) and set(map(str, a)) == set(b) and all(nan_eq(a[k], b[str(k)]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, list) and len(a) == len(b) and all(nan_eq(x, y) for x, y in zip(a, b))
    return a == b
