"""Run provenance: reuses ``tools/write_provenance.py`` of the repository (no copy).

``collect(cmd)`` returns the dict of ``write_provenance.collect`` (commit, branch, dirty flag,
porcelain, sha256 of untracked code, package versions, platform, thread variables, command) with
the bench version added.  Outside a git checkout a reduced record is returned.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, Optional

__all__ = ["repo_root", "collect", "versions"]


def repo_root(start: Optional[str] = None) -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "-C", start or os.getcwd(), "rev-parse",
                                       "--show-toplevel"], text=True, stderr=subprocess.DEVNULL)
        return out.strip() or None
    except Exception:
        return None


def _write_provenance_module(root: str):
    path = os.path.join(root, "tools", "write_provenance.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("_mk_write_provenance", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def collect(cmd: Optional[str] = None, start: Optional[str] = None) -> Dict[str, Any]:
    cmd = cmd or " ".join(sys.argv)
    root = repo_root(start)
    mod = _write_provenance_module(root) if root else None
    if mod is not None:
        info = mod.collect(root, cmd)
        diff = mod.git(root, "diff", "HEAD") if info.get("dirty_tracked") else None
        info["git_diff_head"] = diff
    else:
        info = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repo": root,
                "commit": "unavailable", "command": cmd, "platform": platform.platform()}
    info["bench_versions"] = versions()
    return info
