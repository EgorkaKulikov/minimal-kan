#!/usr/bin/env python3
"""write_provenance.py -- stamp a run folder with code and environment provenance.

Writes <run-dir>/PROVENANCE.md (or --name), a sibling .json and, when the
tracked tree differs from HEAD, a .diff with `git diff HEAD`. Recorded:
commit, branch, dirty flag, `git status --porcelain`, sha256 of untracked
*.py/*.sh files, interpreter and package versions, platform, thread
variables, the command line of the run and the UTC time of the stamp.

Stand-alone: imports nothing from the repository, so it can be called
before, during or after a run without touching the run's code.

Usage (call at the start of every full run, from the repository root):
    python tools/write_provenance.py --run-dir experiments/grant_kan/T-ML-X/raw \
        --cmd "python .../run_x.py --mode full" [--repo .] [--name PROVENANCE]
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

PACKAGES = ("torch", "numpy", "scipy", "mpmath", "pandas", "matplotlib")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "PYTHONPATH")


def git(repo, *args):
    try:
        return subprocess.check_output(["git", "-C", repo, *args], text=True,
                                       stderr=subprocess.DEVNULL)
    except Exception:
        return None


def versions():
    from importlib.metadata import version
    out = {"python": platform.python_version(), "executable": sys.executable}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except Exception:
            out[p] = "not installed"
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(repo, cmd):
    status = git(repo, "status", "--porcelain") or ""
    code = {}
    for ln in status.splitlines():
        if ln.startswith("?? "):
            p = os.path.join(repo, ln[3:])
            if os.path.isfile(p) and p.endswith((".py", ".sh")):
                code[ln[3:]] = sha256(p)
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo": os.path.abspath(repo),
        "commit": (git(repo, "rev-parse", "HEAD") or "unavailable").strip(),
        "branch": (git(repo, "rev-parse", "--abbrev-ref", "HEAD") or "?").strip(),
        "dirty": bool(status.strip()),
        "dirty_tracked": bool((git(repo, "diff", "HEAD", "--name-only") or "").strip()),
        "porcelain": status.splitlines(),
        "untracked_code_sha256": code,
        "command": cmd,
        "versions": versions(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "env": {v: os.environ.get(v) for v in THREAD_VARS},
    }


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
    info = collect(repo, a.cmd)
    print(write(a.run_dir, a.name, info, git(repo, "diff", "HEAD") or "", a.note))


if __name__ == "__main__":
    main()
