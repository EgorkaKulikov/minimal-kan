"""AR-12 / CL-1: no migration history in library docstrings; dead KANLayer.describe_edges removed."""
import re
from pathlib import Path

import minimal_kan
from minimal_kan.nn import KANLayer

SRC = Path(minimal_kan.__file__).resolve().parent
PAT = re.compile(r"\bformer(ly)?\b|minimal_kan\.(core|kan2)\b|grant_bench|edges_own|compute12c|T-ML-")


def test_no_history_mentions_in_library():
    hits = [f"{p.relative_to(SRC)}:{i}" for p in SRC.rglob("*.py")
            for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if PAT.search(ln)]
    assert hits == []


def test_dead_describe_edges_removed():
    assert not hasattr(KANLayer, "describe_edges")
