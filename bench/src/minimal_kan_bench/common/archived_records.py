"""Read archived experiment records from JSON and JSONL files."""

from __future__ import annotations

import glob as _glob
import json
import os
from typing import Any, List, Optional, Sequence

from ..runner import read_records


def _read_one(path: str) -> List[Any]:
    if path.endswith(".jsonl"):
        return list(read_records(path))
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    obj = json.loads(text)
    return obj if isinstance(obj, list) else [obj]


def legacy_raw(path_or_glob: str | Sequence[str], root: Optional[str] = None) -> List[Any]:
    """Read former raw files in place (json or jsonl); a glob or a list of paths/globs is allowed.

    Relative paths are resolved against ``root`` (default: the current directory).  Files are read in
    sorted order; a pattern that matches nothing raises ``FileNotFoundError`` (a silent empty read
    would turn criterion 1 into a comparison of nothing)."""
    pats = [path_or_glob] if isinstance(path_or_glob, str) else list(path_or_glob)
    out: List[Any] = []
    for p in pats:
        full = p if os.path.isabs(p) or root is None else os.path.join(root, p)
        files = sorted(_glob.glob(full))
        if not files:
            raise FileNotFoundError(f"no former raw file matches {full!r}")
        for f in files:
            out.extend(_read_one(f))
    return out
