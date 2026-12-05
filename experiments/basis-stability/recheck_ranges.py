#!/usr/bin/env python3
"""Recheck the documented E15 range grid with the installed stable implementation.

This is a numerical regression scan, not training. Historical raw records are
never overwritten. Install the library and bench from this checkout first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON output file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must not exist; historical and reference results are preserved")
    import torch
    from minimal_kan_bench.suites.approx_e import _bs_blocks as blocks
    root = Path(__file__).resolve().parents[2]
    source = Path(blocks.__file__).resolve()
    if not source.is_relative_to(root):
        parser.error("install minimal-kan and bench from this checkout, not another clone")
    started = time.monotonic()
    torch.set_num_threads(1)
    ranges = {family: blocks.working_range(family, "local") for family in ("T", "H")}
    borders = [blocks.borders(family, tolerance, "local")
               for family in ("T", "H") for tolerance in (1e-11, 1e-10)]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [Path(__file__).resolve(), source,
               source.with_name("_bs_measure.py")]
    report = {
        "kind": "current-implementation regression scan; not historical raw replay",
        "commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "source_sha256": {str(p.relative_to(root)): digest(p) for p in sources},
        "frame": "local", "mesh_intervals": [10, 40],
        "upper_grid": blocks.UP, "lower_grid": blocks.LO,
        "ranges": ranges, "borders": borders,
        "elapsed_seconds": time.monotonic() - started,
        "new_training_runs": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"ranges": ranges, "borders": borders}, indent=2))


if __name__ == "__main__":
    main()
