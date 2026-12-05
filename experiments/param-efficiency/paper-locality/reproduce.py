#!/usr/bin/env python3
"""Rebuild the stored locality analysis/tables, without fitting or training."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
NAMES = ("tml12L_hl.tex", "tml12L_local.tex", "tml12L_sens.tex")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_body(text):
    return text.split(r"\midrule", 1)[1].split(r"\botrule", 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="New output directory")
    ap.add_argument("--require-byte-match", action="store_true",
                    help="Also fail on caption/legend differences from the manuscript")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        ap.error("--out must not exist; preserved/reference results are never overwritten")
    out.mkdir(parents=True)
    raw = BASE.parent / "results/raw/L/full.jsonl"
    expected = json.loads((BASE / "PROVENANCE.json").read_text())
    if sha(raw) != expected["input"]["sha256"]:
        raise ValueError("Stored raw hash differs from the recovered reference input")
    commands = [
        [sys.executable, str(BASE / "scripts/analyse_region12.py"), str(raw),
         "--json", str(out / "full-region12.json")],
        [sys.executable, str(BASE / "scripts/gen_tml12L.py"),
         str(out / "full-region12.json"), "--out", str(out / "generated")],
    ]
    for i, command in enumerate(commands, 1):
        with (out / f"step-{i}.log").open("w") as log:
            subprocess.run(command, cwd=out, check=True, stdout=log, stderr=subprocess.STDOUT)
    analysis_equal = (json.loads((out / "full-region12.json").read_text()) ==
                      json.loads((BASE / "reference/full-region12.json").read_text()))
    tables = {}
    for name in NAMES:
        generated = out / "generated" / name
        reference = BASE / "reference" / name
        left, right = reference.read_text(), generated.read_text()
        rows_equal = table_body(left) == table_body(right)
        exact = generated.read_bytes() == reference.read_bytes()
        diff = "".join(difflib.unified_diff(left.splitlines(True), right.splitlines(True),
                                           fromfile=f"reference/{name}", tofile=f"generated/{name}"))
        (out / (name + ".diff")).write_text(diff)
        tables[name] = {"table_rows_exact": rows_equal, "bytes_exact": exact,
                        "generated_sha256": sha(generated), "reference_sha256": sha(reference)}
    numerical_match = analysis_equal and all(t["table_rows_exact"] for t in tables.values())
    byte_match = all(t["bytes_exact"] for t in tables.values())
    report = {"raw_sha256": sha(raw), "analysis_json_exact": analysis_equal,
              "tables": tables, "numerical_match": numerical_match, "all_bytes_exact": byte_match,
              "new_model_runs": 0,
              "presentation_difference": "See *.tex.diff; recovered original generator, unchanged captions"}
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not numerical_match:
        raise SystemExit("BLOCKING: recovered numerical analysis or table rows differ")
    if not byte_match:
        print("PRESENTATION MISMATCH: captions/legends differ; see RECOVERY.md and *.tex.diff")
        if args.require_byte_match:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
