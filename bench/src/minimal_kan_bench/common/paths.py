"""Resolution of the data paths of ``analysis.yaml`` (PK-1).

Paths in an analysis spec are absolute or relative to the *repository root* (``experiments/<name>/results/...``).
The root is never derived from the location of the installed package (``Path(__file__).parents[k]``): an
installed (non-editable) ``minimal_kan_bench`` lives in site-packages.  Candidates, in order:

1. ``spec["_exp_dir"]`` if the bench core passes the experiment directory (root = its grandparent);
2. the environment variable ``MKBENCH_REPO``;
3. the git toplevel of the current directory (``provenance.repo_root``);
4. the current directory and its ancestors.

The first candidate under which the path (a glob is allowed) exists is used; if none matches, the path is
returned under the first candidate so that the caller's error message names a meaningful location.
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional

__all__ = ["repo_candidates", "resolve_repo_path"]


def repo_candidates(spec: Optional[Dict[str, Any]] = None) -> List[str]:
    from ..provenance import repo_root
    out: List[str] = []
    exp_dir = (spec or {}).get("_exp_dir")
    if exp_dir:
        out.append(os.path.dirname(os.path.dirname(os.path.abspath(str(exp_dir)))))
    env = os.environ.get("MKBENCH_REPO")
    if env:
        out.append(os.path.abspath(env))
    top = repo_root()
    if top:
        out.append(top)
    d = os.path.abspath(os.getcwd())
    while True:
        out.append(d)
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def resolve_repo_path(path: str, spec: Optional[Dict[str, Any]] = None) -> str:
    """Absolute path of ``path`` (absolute, or relative to the repository root; glob patterns allowed)."""
    if os.path.isabs(path):
        return path
    cands = repo_candidates(spec)
    for root in cands:
        if glob.glob(os.path.join(root, path)):
            return os.path.join(root, path)
    return os.path.join(cands[0], path)
