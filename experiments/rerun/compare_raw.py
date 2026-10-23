#!/usr/bin/env python3
"""Compare a re-run raw JSON with its committed reference (git commit of grant-kan).

Usage: python compare_raw.py <experiments/raw/file.json> [<ref-commit>]
Prints: number of numeric leaves compared, number differing, max relative
difference and its path; and leaves present in only one of the files.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys


def leaves(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{p}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield p, float(o)


def main() -> None:
    path = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else "8db52ac"
    rel = path.split("experiments/", 1)[-1]
    old = json.loads(subprocess.check_output(["git", "show", f"{ref}:experiments/{rel}"]))
    new = json.load(open(path))
    a, b = dict(leaves(new)), dict(leaves(old))
    common = sorted(set(a) & set(b))
    worst, mx, ndiff = None, 0.0, 0
    for k in common:
        x, y = a[k], b[k]
        if x == y or (math.isnan(x) and math.isnan(y)):
            continue
        ndiff += 1
        r = abs(x - y) / max(abs(y), 1e-300)
        if r > mx:
            mx, worst = r, (k, x, y)
    print(f"{rel}: compared {len(common)}, differing {ndiff}, max rel {mx:.3g}")
    if worst:
        print(f"  worst: {worst[0]} new={worst[1]:.6g} ref={worst[2]:.6g}")
    only_new, only_old = set(a) - set(b), set(b) - set(a)
    if only_new or only_old:
        print(f"  only in new: {len(only_new)}, only in ref: {len(only_old)}")


if __name__ == "__main__":
    main()
