"""Paths of the kan2 experiment scripts inside the minimal-kan repository.

Every script in experiments/scripts/kan2 imports this module (``import _paths as _P``);
the directory of the running script is on sys.path, so no installation is needed.
Importing the module also puts ``src/`` (package ``kan2`` and the first-paper modules)
and this directory on sys.path.
"""
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent            # experiments/scripts/kan2
REPO = SCRIPTS.parents[2]                             # repository root
SRC = REPO / "src"                                    # src/kan2 + flat first-paper modules
RAW = REPO / "experiments" / "raw" / "kan2"           # raw results of the kan2 experiments
TABLES = REPO / "experiments" / "tables" / "kan2"
PLANS = REPO / "docs" / "kan2" / "plans"              # frozen experiment plans
STAMP = REPO / "tools" / "repro_stamp.py"             # reproducibility stamp

for _p in (str(SRC), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
