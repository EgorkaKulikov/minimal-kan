"""Content identity for live resume, separate from archived config hashes."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import tempfile
from functools import cached_property
from pathlib import Path

from .config import ConfigError
from .plan import job_hash
from .provenance import execution_sources, sha256, versions


def fingerprint(value) -> str:
    blob = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def execution_base(cfg, task, cell, inputs) -> str:
    return fingerprint([job_hash(cfg, cell), inputs.for_cell(task, cell)])


def execution_hash(task, cell, base) -> str:
    return fingerprint([base, task.input_value(cell)])


def matches_execution(expected, key, row) -> bool:
    return key[0] in expected and row.get("execution_hash") == expected[key[0]]


def _selection_path(path, cfg) -> Path:
    cfg_data = cfg.to_dict()
    for key in ("name", "description", "aliases", "output"):
        cfg_data.pop(key, None)
    return Path(f"{path}.execution-{fingerprint(cfg_data)[:16]}.json")


def write_execution_selection(path, cfg, hashes) -> None:
    """Publish the selected generation for this configuration, even on a no-op resume."""
    dest = _selection_path(path, cfg)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(hashes, f, sort_keys=True)
            f.close()
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)


def stored_execution_filter(plan, path, records):
    """Use recorded selections offline; never inspect the code or data that produced the journal."""
    from .compare import record_key

    if not any(r.get("execution_hash") for r in records):
        return None  # Historical journals predate live execution identities.
    src = _selection_path(path, plan.cfg)
    try:
        hashes = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(hashes, dict) or not all(isinstance(v, str) and len(v) == 64 for v in hashes.values()):
            raise ValueError("invalid execution selection")
    except (OSError, ValueError) as e:
        if not any(r.get("execution_hash") and plan.matching_cell(record_key(r)[:2], r.get("job_hash"))
                   is not None for r in records):
            return None  # The journal only has stamped rows from other configurations.
        raise ConfigError(f"{plan.cfg.name}: cannot read execution selection {src}; restore it with the "
                          "journal or run this configuration again") from e

    def accept(key, row):
        return matches_execution(hashes, key, row) if key[0] in hashes else not row.get("execution_hash")

    return accept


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
