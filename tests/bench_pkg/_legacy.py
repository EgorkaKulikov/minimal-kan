"""Former harness modules (experiments/paper-ml/common), loaded by path for parity tests."""
from __future__ import annotations

import importlib.util
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COMMON = os.path.join(ROOT, "experiments", "paper-ml", "common")


def load(name: str):
    key = f"_mkb_legacy_{name}"
    if key in sys.modules:
        return sys.modules[key]
    sys.path.insert(0, COMMON)
    try:
        spec = importlib.util.spec_from_file_location(key, os.path.join(COMMON, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(COMMON)
    return mod
