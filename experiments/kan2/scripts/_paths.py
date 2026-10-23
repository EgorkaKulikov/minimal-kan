"""Paths of the kan2 experiment scripts inside the minimal-kan repository.

Every script in experiments/kan2/scripts imports this module (``import _paths as _P``);
the directory of the running script is on sys.path, so no installation is needed.
Importing the module also puts this directory on sys.path; the package
``minimal_kan`` comes from ``pip install -e .``.
"""
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent            # experiments/kan2/scripts
REPO = SCRIPTS.parents[2]                             # repository root
SRC = REPO / "src" / "minimal_kan"                    # package sources (kan2, core, bench)
RAW = REPO / "experiments" / "kan2" / "raw"           # raw results of the kan2 experiments
TABLES = REPO / "experiments" / "kan2" / "tables"
PLANS = REPO / "archive" / "docs" / "kan2" / "plans"  # frozen experiment plans (archived)
STAMP = REPO / "tools" / "repro_stamp.py"             # reproducibility stamp

for _p in (str(SCRIPTS),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
