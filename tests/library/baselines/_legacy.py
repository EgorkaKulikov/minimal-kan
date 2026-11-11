"""Puts tests/library/legacy on sys.path so that `import mk_legacy...` finds the frozen copies of
the former implementations (tests/library/legacy/README.md)."""
import sys
from pathlib import Path

_DIR = str(Path(__file__).resolve().parents[1] / "legacy")
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
