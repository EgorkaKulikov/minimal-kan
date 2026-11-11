"""Golden fixtures of the former implementations (tests/library/data/golden, README.md there).

``load(name)`` returns ``(arrays, values)``: ``arrays[key]`` is a float64/int ``torch.Tensor`` (from
``<name>.npz``), ``values[key]`` a JSON value (from ``<name>.json``).  The fixtures were produced by
``make_golden.py`` at the commit recorded in each JSON file, from the former modules (core, kan2,
grant_bench, the frozen mk_legacy copies and experiments/paper-ml), with the inputs and seeds of the
tests that read them.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

DIR = Path(os.environ.get("MK_GOLDEN_DIR") or Path(__file__).resolve().parent / "data" / "golden")


class _Arrays:
    def __init__(self, npz):
        self._npz = npz

    def __getitem__(self, key: str) -> torch.Tensor:
        return torch.from_numpy(np.array(self._npz[key]))

    def __contains__(self, key: str) -> bool:
        return key in self._npz.files


@lru_cache(maxsize=None)
def load(name: str, directory: str = str(DIR)):
    d = Path(directory)
    arrays = _Arrays(np.load(d / f"{name}.npz"))
    values = json.loads((d / f"{name}.json").read_text())["values"]
    return arrays, values
