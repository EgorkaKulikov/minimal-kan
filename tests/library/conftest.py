"""Puts tests/library on sys.path so that the test modules find ``mk_golden`` (golden-fixture loader)."""
import sys
from pathlib import Path

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
