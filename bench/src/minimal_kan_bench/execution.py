"""Content identity for live resume, separate from archived config hashes."""
from __future__ import annotations

import glob
import hashlib
import json
from functools import cached_property
from pathlib import Path

from .provenance import execution_sources, sha256, versions


def fingerprint(value) -> str:
    blob = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class ExecutionInputs:
    """Snapshot declared file inputs once per launch, not once per cell or worker."""

    def __init__(self) -> None:
        self._patterns_seen = {}
        self._digests = {}

    def _file(self, path: Path) -> str | None:
        if path not in self._digests:
            try:
                self._digests[path] = sha256(path)
            except FileNotFoundError:
                self._digests[path] = None
        return self._digests[path]

    def _expand(self, pattern: str) -> dict:
        if pattern not in self._patterns_seen:
            path = Path(pattern)
            files = ([path] if path.is_file() else
                     sorted(Path(p) for p in glob.glob(pattern, recursive=True) if Path(p).is_file()))
            self._patterns_seen[pattern] = {
                "pattern": pattern, "files": {str(p): self._file(p.resolve()) for p in files}
            }
        return self._patterns_seen[pattern]

    @cached_property
    def sources(self) -> dict:
        out = {}
        for name, origin in execution_sources().items():
            files = [origin] if origin.is_file() else sorted(origin.rglob("*.py"))
            root = origin if origin.is_dir() else origin.parent
            out[name] = {"origin": str(origin), "sha256": fingerprint({
                str(p.relative_to(root)): self._file(p.resolve()) for p in files
            })}
        return out

    @cached_property
    def _code(self) -> str:
        return fingerprint({"sources": {n: v["sha256"] for n, v in self.sources.items()},
                            "versions": versions()})

    def for_cell(self, task, cell) -> str:
        return fingerprint([self._code, [self._expand(p) for p in task.input_paths(cell)]])

    def manifest(self) -> dict:
        return {"sources": self.sources, "inputs": list(self._patterns_seen.values())}
