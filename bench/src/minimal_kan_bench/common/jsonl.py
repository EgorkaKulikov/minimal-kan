"""Read and append JSONL experiment records independently of the runner."""
from __future__ import annotations

import errno
import json
import os
import warnings
from contextlib import contextmanager
from typing import Any, Dict, List

__all__ = ["read_records", "append_record", "repair_tail"]


@contextmanager
def journal_lock(path: str):
    """Exclude another runner using this journal until the current run finishes."""
    lock_path = os.path.realpath(path) + ".lock"
    # Keep the sidecar inode: unlinking it would allow two processes to lock
    # different files while both write the same journal.
    with open(lock_path, "ab") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise RuntimeError(f"{path}: another run is using this journal") from exc
        yield  # Closing the file releases the lock, also on failure.


def read_records(path: str) -> List[Dict[str, Any]]:
    """Records of a JSONL file (empty list if absent).

    The single reader of runner JSONL files.  A last line that is not valid JSON (a writer killed
    mid-line) is skipped with a ``RuntimeWarning``; an invalid line elsewhere raises ``ValueError``
    naming the file and the line number.
    """
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    last = max((i for i, ln in enumerate(lines) if ln.strip()), default=-1)
    out = []
    for i, ln in enumerate(lines):
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError as e:
            if i == last:
                warnings.warn(f"{path}:{i + 1}: truncated last line skipped ({e})", RuntimeWarning,
                              stacklevel=2)
                continue
            raise ValueError(f"{path}:{i + 1}: invalid JSON line ({e})") from e
    return out


def repair_tail(path: str) -> None:
    """Make ``path`` end with a newline: a complete last line gets its newline, a cut one is dropped."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as fh:
        data = fh.read()
        if data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:].decode("utf-8"))
            fh.write(b"\n")
        except (ValueError, UnicodeDecodeError):
            warnings.warn(f"{path}: truncated last line dropped before appending", RuntimeWarning,
                          stacklevel=3)
            fh.truncate(cut)


def append_record(path: str, rec: Dict[str, Any], *, repair: bool = True) -> None:
    if repair:
        repair_tail(path)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=float, sort_keys=True) + "\n")
