"""Every path named in a provenance record must still resolve.

Provenance records (``PROVENANCE*.json`` / ``PROVENANCE*.md``, ``T-ML-12/full.json``) keep the paths of the
time of the run and are never rewritten.  This test checks that each repository path they mention can be
found today: as is, relative to the record, or after translating the old prefix by the table in
``experiments/PATHS-MOVED.md``.  Paths whose move is not expressible by a directory prefix are listed in
``KNOWN_MOVES`` with their current location; a new unresolved path fails the test.
"""
from __future__ import annotations

import os
import re
import subprocess

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# old path (as written in the record) -> current path. Files moved individually by the restructure.
KNOWN_MOVES = {
    # T-ML-12 scout scripts went to archive/ by the author's decision (commit 161e52f).
    "experiments/grant_kan/T-ML-12/scripts/scout12.py": "archive/experiments/grant_kan/T-ML-12/scripts/scout12.py",
    # tests were regrouped by subpackage (tests/README.md, renaming table).
    "tests/test_paper_gen.py": "tests/experiments/test_paper_gen.py",
    # rerun2 comparison log went to archive/ with the other rerun2 logs.
    "experiments/rerun2/compare-rerun2.json": "archive/experiments/rerun2/logs/compare-rerun2.json",
}

# Run journals (``*.log``, ``*.nohup``, ``*.out``, ``*.err``) were removed from the repository on 2026-11-11 by the
# author's decision; provenance records still name them as the journal of the run. They are available in the git
# history up to the tag ``pre-arch-2026-11`` and are not required to resolve.
REMOVED_JOURNAL = re.compile(r"\.(log|nohup|out|err)$")

_PATH = re.compile(r"((?:experiments|src|tools|tests|docs)/[A-Za-z0-9_./\-]*[A-Za-z0-9_\-]\.[A-Za-z0-9]+)")


def _git_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return out.stdout.split()


def _records(files):
    return [f for f in files if not f.startswith("archive/")
            and re.search(r"(PROVENANCE[^/]*\.(json|md)|T-ML-12/full\.json)$", f)]


def _moves():
    text = open(os.path.join(ROOT, "experiments", "PATHS-MOVED.md"), encoding="utf-8").read()
    rows = re.findall(r"^\|\s*`([^`]+)`[^|]*\|\s*`([^`]+)`", text, re.M)
    return sorted(((o, n) for o, n in rows if "/" in o and "/" in n), key=lambda m: -len(m[0]))


def _exists(p):
    return os.path.exists(os.path.join(ROOT, p))


def _resolve(p, record, moves):
    if p in KNOWN_MOVES:
        return KNOWN_MOVES[p] if _exists(KNOWN_MOVES[p]) else None
    for cand in (p, os.path.join(os.path.dirname(record), p)):
        if _exists(cand):
            return cand
    for old, new in moves:                       # longest prefix first
        if p.startswith(old):
            for cand in (new + p[len(old):], os.path.join(new, os.path.basename(p))):
                if _exists(cand):
                    return cand
    return None


def test_provenance_paths_resolve():
    files = _git_files()
    moves = _moves()
    records = _records(files)
    assert records, "no provenance records found"
    missing = []
    n = 0
    for rec in records:
        text = open(os.path.join(ROOT, rec), encoding="utf-8", errors="replace").read()
        for p in sorted(set(_PATH.findall(text))):
            n += 1
            if REMOVED_JOURNAL.search(p):
                continue
            if _resolve(p, rec, moves) is None:
                missing.append(f"{rec}: {p}")
    assert n > 100, f"only {n} paths found; the path pattern no longer matches the records"
    assert not missing, ("paths in provenance records that no longer resolve (add a row to "
                         "experiments/PATHS-MOVED.md or to KNOWN_MOVES):\n  " + "\n  ".join(missing))


def test_known_moves_targets_exist():
    for old, new in KNOWN_MOVES.items():
        assert _exists(new), f"KNOWN_MOVES target of {old} is missing: {new}"
