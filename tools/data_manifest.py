#!/usr/bin/env python3
"""sha256 manifest of the input data and the stored raw results of the experiments.

  python tools/data_manifest.py --write    # regenerate experiments/DATA-MANIFEST.sha256
  python tools/data_manifest.py --check    # verify the listed files (exit 1 on a problem, see below)
  python tools/data_manifest.py --check --strict   # also fail on raw files not in the manifest
  python tools/data_manifest.py --check --only ETTh1.csv ETTm1.csv   # check only these basenames

--check fails (exit 1) on a digest mismatch, on a listed experiments/ file that is absent and on an --only
name that matches no listed file. The ETT reference digests are required for a full check, even
when the CSV files are absent. Raw files present on disk but not in the manifest are reported as
"unlisted" (a warning; an error with --strict).

Listed: the ETT csv files of T-ML-11 (third_party/Time-Series-Library/dataset/ETT-small/, not in git;
missing ones are reported, not an error) and every tracked experiments/**/raw/**/*.json|*.jsonl.
--write retains the published ETT digests and regenerates only those of tracked raw files.
Format: `sha256  path` (sha256sum-compatible), paths relative to the repository root, sorted.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = os.path.join(ROOT, "experiments", "DATA-MANIFEST.sha256")
ETT = ["third_party/Time-Series-Library/dataset/ETT-small/ETTh1.csv",
       "third_party/Time-Series-Library/dataset/ETT-small/ETTm1.csv"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "experiments"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split()
    return sorted(p for p in out if "/raw/" in p and p.endswith((".json", ".jsonl")))


def write() -> int:
    # These digests identify the published inputs, not the local copies of the datasets.
    try:
        entries = {p: digest for digest, p in _manifest() if p in ETT}
    except FileNotFoundError:
        entries = {}
    if _report_missing_ett(entries):
        return 1
    entries.update((p, sha256(os.path.join(ROOT, p))) for p in raw_files())
    with open(MANIFEST, "w") as f:
        for p, digest in sorted(entries.items()):
            f.write(f"{digest}  {p}\n")
    print(f"{os.path.relpath(MANIFEST, ROOT)}: {len(entries)} files")
    return 0


def _manifest() -> list[tuple[str, str]]:
    with open(MANIFEST, encoding="utf-8") as fh:
        return [tuple(ln.rstrip("\n").split("  ", 1)) for ln in fh if ln.strip()]


def _report_missing_ett(listed) -> int:
    missing = [p for p in ETT if p not in listed]
    for p in missing:
        print(f"ERROR: no reference digest for {p}; restore it from the published manifest")
    return len(missing)


def raw_on_disk() -> list[str]:
    """Every experiments/**/raw/**/*.json|*.jsonl present on disk (tracked or not), relative to ROOT."""
    out = []
    for d, _, files in os.walk(os.path.join(ROOT, "experiments")):
        rel = os.path.relpath(d, ROOT)
        if "/raw" not in "/" + rel.replace(os.sep, "/") + "/" or os.path.islink(d):
            continue
        out += [os.path.join(rel, f).replace(os.sep, "/") for f in files if f.endswith((".json", ".jsonl"))]
    return sorted(p for p in out if "/raw/" in p)


def check(only: list[str] | None, strict: bool = False) -> int:
    bad = absent = missing = ok = 0
    entries = _manifest()
    if only:
        unmatched = sorted(set(only) - {os.path.basename(p) for _, p in entries})
        for n in unmatched:
            print(f"ERROR: --only {n}: no listed file has this name")
        if unmatched:
            return 1
    for digest, p in entries:
        if only and os.path.basename(p) not in only:
            continue
        full = os.path.join(ROOT, p)
        if not os.path.exists(full):
            if p in ETT:          # third_party data, not in git: may be absent
                absent += 1
                print(f"absent: {p}")
            else:
                missing += 1
                print(f"MISSING: {p}")
        elif sha256(full) != digest:
            bad += 1
            print(f"MISMATCH: {p}")
        else:
            ok += 1
    listed = {p for _, p in entries}
    if not only:
        missing += _report_missing_ett(listed)
    unlisted = [] if only else [p for p in raw_on_disk() if p not in listed]
    for p in unlisted:
        print(f"{'ERROR' if strict else 'warning'}: unlisted: {p}")
    print(f"{ok} ok, {bad} mismatch, {missing} missing, {absent} absent, {len(unlisted)} unlisted")
    return 1 if bad or missing or (strict and unlisted) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="basenames to check (with --check)")
    ap.add_argument("--strict", action="store_true", help="--check: unlisted raw files are an error")
    a = ap.parse_args(argv)
    return write() if a.write else check(a.only, a.strict)


if __name__ == "__main__":
    sys.exit(main())
