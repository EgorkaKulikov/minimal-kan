"""Collect provenance for benchmark runs and the standalone stamp command.

``collect(cmd)`` adds benchmark package versions to a Git and environment
stamp. Outside a Git checkout it returns a reduced record.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

__all__ = ["PACKAGES", "collect", "collect_repo", "git", "repo_root", "versions"]


def repo_root(start: Optional[str] = None) -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "-C", start or os.getcwd(), "rev-parse",
                                       "--show-toplevel"], text=True, stderr=subprocess.DEVNULL)
        return out.strip() or None
    except Exception:
        return None


PACKAGES = ("torch", "numpy", "scipy", "mpmath", "pandas", "matplotlib")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "PYTHONPATH")


def git(repo, *args):
    try:
        return subprocess.check_output(["git", "-C", repo, *args], text=True,
                                       stderr=subprocess.DEVNULL)
    except Exception:
        return None


def _environment_versions():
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


def execution_sources() -> dict[str, Path]:
    """Filesystem sources of the packages actually imported by this process."""
    import minimal_kan
    import minimal_kan_bench

    sources = {}
    for mod in (minimal_kan_bench, minimal_kan):
        path = Path(mod.__file__).resolve()
        sources[mod.__name__] = path.parent if hasattr(mod, "__path__") else path
    return sources


def collect_repo(repo, cmd):
    """Collect a full provenance stamp for the given repository and command."""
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
        "versions": _environment_versions(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "env": {v: os.environ.get(v) for v in THREAD_VARS},
    }


def versions() -> Dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    from . import __version__

    out = {"python": platform.python_version()}
    for p in ("torch", "numpy", "minimal-kan"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "not installed"
    out["minimal-kan-bench"] = __version__  # Preserve the recorded key for the checkout runner.
    return out


def timing_environment() -> str:
    """Stable host and execution-settings identity, excluding transient load."""
    mac = uuid.getnode()
    # getnode() can fall back to a random multicast address in each worker.
    if mac & (1 << 40):
        mac = None
    data = (platform.node(), mac, platform.platform(), platform.processor(), os.cpu_count(),
            sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            {v: os.environ.get(v) for v in THREAD_VARS if v != "PYTHONPATH"})
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def execution_versions() -> Dict[str, str]:
    """Dependency identities for live runs, separate from the archived row schema."""
    from importlib.metadata import PackageNotFoundError, distribution

    out = versions()
    # A conservative environment stamp also covers tasks that choose a backend in their own code.
    for name in ("scipy", "mpmath", "pykan", "efficient-kan", "pandas", "scikit-learn",
                 "sktime", "einops", "reformer-pytorch", "local-attention", "PyWavelets",
                 "patool", "sympy", "tqdm"):
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            out[name] = "not installed"
            continue
        out[name] = dist.version
        if origin := dist.read_text("direct_url.json"):
            commit = json.loads(origin).get("vcs_info", {}).get("commit_id")
            if commit:
                out[name] += f"@{commit}"
    return out


def collect(cmd: Optional[str] = None, start: Optional[str] = None) -> Dict[str, Any]:
    cmd = cmd or " ".join(sys.argv)
    root = repo_root(start)
    if root:
        info = collect_repo(root, cmd)
        diff = git(root, "diff", "HEAD") if info.get("dirty_tracked") else None
        info["git_diff_head"] = diff
    else:
        info = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repo": root,
                "commit": "unavailable", "command": cmd, "platform": platform.platform()}
    info["bench_versions"] = versions()
    return info
