#!/usr/bin/env python3
"""write_provenance.py -- stamp a run folder with code and environment provenance.

Writes <run-dir>/PROVENANCE.md (or --name), a sibling .json and, when the
tracked tree differs from HEAD, a .diff with `git diff HEAD`. Recorded:
commit, branch, dirty flag, `git status --porcelain`, sha256 of untracked
*.py/*.sh files, interpreter and package versions, platform, thread
variables, the command line of the run and the UTC time of the stamp.

Uses only the Python standard library and the provenance collector from its
own checkout, not from the repository being stamped.

Usage (call at the start of every full run, from the repository root):
    python tools/write_provenance.py --run-dir experiments/paper-ml/T-ML-X/raw \
        --cmd "python .../run_x.py --mode full" [--repo .] [--name PROVENANCE]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "src"))
from minimal_kan_bench.provenance import PACKAGES, collect_repo, git


def write(run_dir, name, info, diff, note):
    os.makedirs(run_dir, exist_ok=True)
    base = os.path.join(run_dir, name)
    if diff:
        with open(base + ".diff", "w") as fh:
            fh.write(diff)
        info["diff_file"] = name + ".diff"
    with open(base + ".json", "w") as fh:
        json.dump(info, fh, indent=1)
    v = info["versions"]
    lines = [f"# Provenance ({info['utc']})", "",
             f"- repository: `{info['repo']}`",
             f"- commit: `{info['commit']}` (branch `{info['branch']}`)",
             f"- dirty: {info['dirty']} (tracked changes: {info['dirty_tracked']})",
             f"- command: `{info['command'] or 'not given'}`",
             f"- python {v['python']} (`{v['executable']}`); "
             + ", ".join(f"{p} {v[p]}" for p in PACKAGES),
             f"- platform: {info['platform']}, {info['cpu_count']} CPUs",
             "- env: " + ", ".join(f"{k}={val}" for k, val in info["env"].items()), ""]
    if note:
        lines += ["## Note", "", note, ""]
    lines += ["## git status --porcelain", "", "```"]
    lines += (info["porcelain"] or ["(clean)"]) + ["```", ""]
    if info["untracked_code_sha256"]:
        lines += ["## Untracked code (sha256)", ""]
        lines += [f"- `{k}` {h}" for k, h in info["untracked_code_sha256"].items()] + [""]
    lines += [f"Tracked diff vs HEAD: `{info.get('diff_file', 'none')}`.", ""]
    with open(base + ".md", "w") as fh:
        fh.write("\n".join(lines))
    return base + ".md"


def main():
    ap = argparse.ArgumentParser(description="stamp a run folder with provenance")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--repo", default=None, help="repository root (default: git toplevel of cwd)")
    ap.add_argument("--cmd", default=None, help="command line of the run")
    ap.add_argument("--name", default="PROVENANCE")
    ap.add_argument("--note", default=None, help="free text added to the .md")
    a = ap.parse_args()
    repo = a.repo or (git(".", "rev-parse", "--show-toplevel") or ".").strip()
    info = collect_repo(repo, a.cmd)
    print(write(a.run_dir, a.name, info, git(repo, "diff", "HEAD") or "", a.note))


if __name__ == "__main__":
    main()
