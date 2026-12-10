"""JSON helpers of the suites (CL-6): one implementation each.

``jsonable(obj, default=float)`` -- JSON normalisation of a result (tuples -> lists, numpy / torch scalars ->
float via ``default``, int dict keys -> str), exactly ``json.loads(json.dumps(obj, default=default))``.  It is
NOT a plain copy (``copy.deepcopy`` would keep tuples and numpy scalars and change the stored analysis), so the
suites call this one function instead of repeating the round trip.

JSONL files are read by the core reader ``minimal_kan_bench.common.jsonl.read_records``.
"""
from __future__ import annotations

import json
from typing import Any, Callable

__all__ = ["jsonable"]


def jsonable(obj: Any, default: Callable[[Any], Any] = float) -> Any:
    return json.loads(json.dumps(obj, default=default))
