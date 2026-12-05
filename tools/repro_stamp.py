#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""repro_stamp.py -- environment reproducibility stamp for an experiment report.

Collect a machine-checkable snapshot of the environment that produced a
numerical result: code commit and working-tree cleanliness, interpreter and
library versions, platform and CPU count, BLAS thread-count environment
variables, and result-file sha256 checksums. Insert the snapshot into the
"Environment capture" section of the report (`templates/experiment-report.md`);
table rows follow that template exactly.

The collected fields have two different evidential roles:

* MEASUREMENTS -- collected from the running machine: `timestamp_utc`,
  git HEAD / branch / `dirty`, `python`, `packages`, `java`, `platform`,
  `blas_threads`, `files` (sha256, size).
* AUTHOR DECLARATIONS -- `--seeds` and `--command` are recorded as supplied,
  without verification: the script cannot determine which seeds and command
  were actually used. Consistency with the reproduction notes' front matter
  is checked by `tools/check_ml_experiment.py`, not by this tool.

The stamp records WHERE and WITH WHAT the result was obtained; it does not
establish correctness of the result, which requires independent validation
(`rules/numerical-validation-rules.md`).

Usage:
    python3 tools/repro_stamp.py [--repo PATH] [--extra-repo NAME=PATH ...]
                                 [--packages a,b,c] [--java]
                                 [--files F ...] [--seeds S] [--command "..."]
                                 [--json] [--quiet] [--out FILE]

    --repo PATH        project repository root; default:
                       `git rev-parse --show-toplevel` from the current directory;
    --extra-repo N=P   additional repository (e.g. external numerical-method
                       code); this option can be repeated;
    --packages a,b,c   Python distribution names; obtain versions through
                       importlib.metadata; mark standard-library modules
                       `builtin` and missing packages `not installed`;
    --java             also collect `java -version` (required: if missing,
                       mark `unavailable` and the stamp partial) and `kotlinc -version`
                       (optional: absence from PATH is recorded as `not found`
                       and does not affect the exit code);
    --files F ...      result files: sha256, size, relative path;
                       a missing file is an error (a stamp without it is unusable);
    --seeds S          declared seeds (string, recorded as supplied);
    --command "..."    declared run command (string, recorded as supplied);
    --json             full JSON dictionary instead of Markdown;
    --quiet            print nothing (exit code only; `--out` still writes
                       to the requested file);
    --out FILE         write output to a file instead of stdout.

Exit codes:
    0 -- complete stamp;
    1 -- argument error, missing `--files` input, or failure writing `--out`;
    2 -- partial capture: git or java (with `--java`) is unavailable; the stamp
         is emitted with unavailable fields marked `unavailable` and a reason;
         absence of kotlinc does not make the stamp partial.

Uses only the Python 3.10+ standard library and requires no pip dependencies
(see tools/README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

# --- Exit codes ----------------------------------------------------------
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_PARTIAL = 2

# --- Constants --------------------------------------------------------------
BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# The header and table rows follow templates/experiment-report.md,
# section "Environment capture"; update both when the template changes.
TABLE_HEADER = ("| Item | Value |", "|---|---|")
ROW_LIBS = "Library versions"
ROW_SEED = "Seed"
ROW_GIT = "git SHA"
ROW_CPU = "CPU architecture"
ROW_BLAS = "BLAS thread count"

UNSET = "unset"
NOT_INSTALLED = "not installed"
NOT_FOUND = "not found"
BUILTIN = "builtin"
UNAVAILABLE = "unavailable"

# Tools required by `--java`: their absence makes the stamp partial;
# kotlinc is not listed because it is optional.
JAVA_REQUIRED_TOOLS = ("java",)

# kotlinc starts a JVM; timeout in seconds.
SUBPROCESS_TIMEOUT = 60


class StampError(Exception):
    """Error that makes the stamp unusable (exit code 1)."""


# --- External commands --------------------------------------------------------
def _run(cmd: list[str], cwd: str | None = None,
         timeout: int = SUBPROCESS_TIMEOUT) -> tuple[int, str, str]:
    """Run a command; return (exit code, stdout, stderr), stripping trailing whitespace.

    Raise OSError / subprocess.TimeoutExpired; the caller decides
    whether to mark this `unavailable`.
    """
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          timeout=timeout)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _git(path: str, *args: str) -> tuple[int, str, str]:
    return _run(["git", "-C", path, *args])


# --- git --------------------------------------------------------------------
def default_repo_root() -> str:
    """Git repository root from cwd; on failure, return cwd itself (the git capture
    will then mark it `unavailable`)."""
    cwd = os.getcwd()
    if shutil.which("git") is None:
        return cwd
    try:
        rc, out, _ = _git(cwd, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.TimeoutExpired):
        return cwd
    return out if rc == 0 and out else cwd


def collect_git(path: str) -> dict:
    """HEAD (full and short), branch, and `dirty` flag from `status --porcelain`.

    Any failure to capture the data is recorded as `unavailable` with a reason;
    exceptions do not escape.
    """
    info: dict = {"path": os.path.abspath(path)}
    if shutil.which("git") is None:
        info[UNAVAILABLE] = "git not found in PATH"
        return info
    if not os.path.isdir(path):
        info[UNAVAILABLE] = f"directory does not exist: {path}"
        return info
    try:
        rc, out, err = _git(path, "rev-parse", "--show-toplevel")
        if rc != 0:
            info[UNAVAILABLE] = f"not a git repository: {err or path}"
            return info
        info["toplevel"] = out
        info["name"] = os.path.basename(out.rstrip(os.sep)) or out

        rc, head, err = _git(path, "rev-parse", "HEAD")
        if rc != 0:
            info[UNAVAILABLE] = f"no HEAD (repository without commits?): {err}"
            return info
        info["head"] = head
        rc, short, _ = _git(path, "rev-parse", "--short", "HEAD")
        info["head_short"] = short if rc == 0 and short else head[:7]

        rc, branch, _ = _git(path, "rev-parse", "--abbrev-ref", "HEAD")
        # detached HEAD returns the literal "HEAD"; record it as returned.
        info["branch"] = branch if rc == 0 and branch else UNAVAILABLE

        rc, status, err = _git(path, "status", "--porcelain")
        if rc != 0:
            info["dirty"] = UNAVAILABLE
            info["status_error"] = err
        else:
            changed = [ln for ln in status.splitlines() if ln.strip()]
            info["dirty"] = bool(changed)
            info["changed_paths"] = len(changed)
    except (OSError, subprocess.TimeoutExpired) as exc:
        info[UNAVAILABLE] = f"git could not be started: {exc}"
    return info


def parse_extra_repos(items: list[str]) -> dict[str, str]:
    repos: dict[str, str] = {}
    for item in items:
        name, sep, path = item.partition("=")
        name, path = name.strip(), path.strip()
        if not sep or not name or not path:
            raise StampError(f"--extra-repo expects NAME=PATH, received: {item!r}")
        if name in repos:
            raise StampError(f"--extra-repo: duplicate name: {name}")
        repos[name] = path
    return repos


# --- Python and packages --------------------------------------------------------
def collect_python() -> dict:
    return {
        "version": sys.version,
        "version_short": platform.python_version(),
        "executable": sys.executable,
        "implementation": platform.python_implementation(),
    }


def parse_packages(spec: str | None) -> list[str]:
    if not spec:
        return []
    return [p.strip() for p in spec.split(",") if p.strip()]


def collect_packages(names: list[str]) -> dict[str, str]:
    """Distribution version from importlib.metadata; for a standard-library
    module return `builtin`, otherwise `not installed`."""
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    result: dict[str, str] = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
            continue
        except importlib.metadata.PackageNotFoundError:
            pass
        top = name.split(".")[0]
        if top in stdlib or top in sys.builtin_module_names:
            result[name] = BUILTIN
        else:
            result[name] = NOT_INSTALLED
    return result


# --- Java / Kotlin ----------------------------------------------------------
def _tool_version(exe: str, *args: str, optional: bool = False) -> str:
    """First nonempty version line (`java -version` writes to stderr);
    absence from PATH or a failure yields a string beginning with `unavailable`.
    For an optional tool, absence from PATH yields `not found`."""
    if shutil.which(exe) is None:
        marker = NOT_FOUND if optional else UNAVAILABLE
        return f"{marker}: {exe} not found in PATH"
    try:
        rc, out, err = _run([exe, *args])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{UNAVAILABLE}: {exe} could not be started: {exc}"
    text = "\n".join(s for s in (err, out) if s)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if rc != 0 or not lines:
        return f"{UNAVAILABLE}: {exe} exited with code {rc}"
    return lines[0]


def collect_java() -> dict[str, str]:
    """`java` is required (affects `partial`); `kotlinc` is optional."""
    return {
        "java": _tool_version("java", "-version"),
        "kotlinc": _tool_version("kotlinc", "-version", optional=True),
    }


# --- Platform and BLAS -------------------------------------------------------
def collect_platform() -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or UNAVAILABLE,
        "cpu_count": os.cpu_count(),
    }


def collect_blas_threads() -> dict[str, str]:
    return {var: os.environ.get(var, UNSET) for var in BLAS_THREAD_VARS}


# --- Result files ---------------------------------------------------------
def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_files(paths: list[str], base: str) -> list[dict]:
    """sha256, size, and path relative to `base` (absolute if outside
    `base`). A missing file raises StampError."""
    base_abs = os.path.abspath(base)
    entries: list[dict] = []
    for p in paths:
        if not os.path.isfile(p):
            raise StampError(f"result file not found: {p}")
        p_abs = os.path.abspath(p)
        try:
            rel = os.path.relpath(p_abs, base_abs)
        except ValueError:  # different drives on Windows
            rel = p_abs
        if rel.startswith(os.pardir):
            rel = p_abs
        try:
            entries.append({
                "path": rel.replace(os.sep, "/"),
                "size": os.path.getsize(p_abs),
                "sha256": sha256_of(p_abs),
            })
        except OSError as exc:
            raise StampError(f"could not read {p}: {exc}") from exc
    return entries


# --- Stamp construction ------------------------------------------------------------
def build_stamp(repo: str, extra_repos: dict[str, str], packages: list[str],
                want_java: bool, files: list[str], seeds: str | None,
                command: str | None) -> dict:
    stamp: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": collect_git(repo),
        "extra_repos": {name: collect_git(path)
                        for name, path in extra_repos.items()},
        "python": collect_python(),
        "packages": collect_packages(packages),
        "java": collect_java() if want_java else None,
        "platform": collect_platform(),
        "blas_threads": collect_blas_threads(),
        "files": collect_files(files, repo),
        # Author declarations, not measurements (see the docstring).
        "seeds": seeds,
        "command": command,
    }
    stamp["partial"] = is_partial(stamp)
    return stamp


def is_partial(stamp: dict) -> bool:
    """True if at least one required measurement (git, java) is marked
    `unavailable`; ignore the status of optional kotlinc."""
    repos = [stamp["repo"], *stamp["extra_repos"].values()]
    if any(UNAVAILABLE in r or r.get("dirty") == UNAVAILABLE for r in repos):
        return True
    java = stamp.get("java")
    if java and any(java.get(tool, "").startswith(UNAVAILABLE)
                    for tool in JAVA_REQUIRED_TOOLS):
        return True
    return False


# --- Markdown ---------------------------------------------------------------
def _fmt_repo(label: str | None, info: dict) -> str:
    name = label or info.get("name") or os.path.basename(info["path"])
    if UNAVAILABLE in info:
        return f"{name}: {UNAVAILABLE} ({info[UNAVAILABLE]})"
    branch = info.get("branch", UNAVAILABLE)
    dirty = info.get("dirty")
    if dirty is True:
        tree = f"dirty, {info.get('changed_paths', '?')} paths"
    elif dirty is False:
        tree = "clean"
    else:
        tree = f"dirty={UNAVAILABLE}"
    return f"{name}: {info['head_short']} ({info['head']}; {branch}; {tree})"


def _cell(text: str) -> str:
    """Escape vertical bars and newlines in a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(stamp: dict) -> str:
    py = stamp["python"]
    libs = [f"{py['implementation']} {py['version_short']}"]
    libs += [f"{name} {ver}" for name, ver in stamp["packages"].items()]
    if stamp.get("java"):
        libs += [f"{k}: {v}" for k, v in stamp["java"].items()]

    seeds = stamp.get("seeds")
    seed_cell = seeds if seeds else "not specified (`--seeds`)"

    repos = [_fmt_repo(None, stamp["repo"])]
    repos += [_fmt_repo(name, info)
              for name, info in stamp["extra_repos"].items()]

    pl = stamp["platform"]
    cpu = f"{pl['machine']}; {pl['platform']}; cores: {pl['cpu_count']}"
    if pl["processor"] != UNAVAILABLE and pl["processor"] != pl["machine"]:
        cpu = f"{pl['machine']} ({pl['processor']}); {pl['platform']}; cores: {pl['cpu_count']}"

    blas = "; ".join(f"{k}={v}" for k, v in stamp["blas_threads"].items())

    lines = [
        *TABLE_HEADER,
        f"| {ROW_LIBS} | {_cell('; '.join(libs))} |",
        f"| {ROW_SEED} | {_cell(seed_cell)} |",
        f"| {ROW_GIT} | {_cell('; '.join(repos))} |",
        f"| {ROW_CPU} | {_cell(cpu)} |",
        f"| {ROW_BLAS} | {_cell(blas)} |",
        "",
    ]

    if stamp["files"]:
        lines += [
            "Result-file sha256 checksums:",
            "",
            "| File | Bytes | sha256 |",
            "|---|---|---|",
        ]
        lines += [f"| `{_cell(f['path'])}` | {f['size']} | `{f['sha256']}` |"
                  for f in stamp["files"]]
        lines.append("")
    else:
        lines += ["Result-file sha256 checksums: not requested (`--files`).", ""]

    command = stamp.get("command")
    lines.append(f"- timestamp_utc: {stamp['timestamp_utc']}")
    lines.append("- Run command (author declaration): "
                 + (f"`{command}`" if command else "not specified (`--command`)"))
    if stamp["partial"]:
        lines.append("- Partial stamp: some fields are `unavailable` (exit code 2).")
    return "\n".join(lines) + "\n"


# --- CLI --------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Environment reproducibility stamp: git HEAD and tree cleanliness, "
            "language and library versions, platform, BLAS threads, result-file sha256 checksums."
        ),
    )
    parser.add_argument("--repo", default=None,
                        help="project repository root (default: "
                             "git rev-parse --show-toplevel from cwd)")
    parser.add_argument("--extra-repo", action="append", default=[],
                        metavar="NAME=PATH",
                        help="additional repository; can be repeated")
    parser.add_argument("--packages", default=None,
                        help="comma-separated Python distribution names")
    parser.add_argument("--java", action="store_true",
                        help="capture java -version (required) and kotlinc -version "
                             "(optional: absence means not found, not code 2)")
    parser.add_argument("--files", nargs="*", default=[], metavar="F",
                        help="result files for sha256 checksums")
    parser.add_argument("--seeds", default=None,
                        help="declared seeds (recorded as supplied)")
    parser.add_argument("--command", default=None,
                        help="declared run command (recorded as supplied)")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable JSON output")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print to stdout (--out still writes to a file)")
    parser.add_argument("--out", default=None, metavar="FILE",
                        help="write output to a file instead of stdout")
    args = parser.parse_args(argv)

    def fail(msg: str) -> int:
        if not args.quiet:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_ERROR

    repo = args.repo if args.repo is not None else default_repo_root()
    try:
        extra = parse_extra_repos(args.extra_repo)
        stamp = build_stamp(
            repo=repo,
            extra_repos=extra,
            packages=parse_packages(args.packages),
            want_java=args.java,
            files=args.files,
            seeds=args.seeds,
            command=args.command,
        )
    except StampError as exc:
        return fail(str(exc))

    if args.json:
        text = json.dumps(stamp, ensure_ascii=False, indent=2) + "\n"
    else:
        text = render_markdown(stamp)

    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError as exc:
            return fail(f"could not write {args.out}: {exc}")
    elif not args.quiet:
        sys.stdout.write(text)

    return EXIT_PARTIAL if stamp["partial"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
