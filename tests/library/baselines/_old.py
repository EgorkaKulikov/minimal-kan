"""Loaders of the former competitor copies (reference implementations for the parity tests)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load_file(rel: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    path = ROOT / rel
    sys.path.insert(0, str(path.parent))          # the former scripts import their siblings
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod                   # dataclasses resolve annotations via sys.modules
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


def compute12c():
    return load_file("experiments/paper-ml/T-ML-12c/compute12c.py", "_old_compute12c")


def t13core():
    return load_file("experiments/paper-ml/T-ML-13/t13core.py", "_old_t13core")
