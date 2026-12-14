"""Checks for complete, sealed R41 inputs (not scientific acceptance)."""

import hashlib
import importlib.metadata
import json
import os
import platform
import re
from pathlib import Path

REVISION = "d0e0eb31a2e374ff778cbc33d48a3836a0f6b78b"
JOBS_SHA = "2de532bf06a5576f6aec5848532a499ee66251093c34c1e637710d4dd8425723"
PLAN_SHA = "10cbabb5de13d69a52029342f6734668af3378400c0c36f685564933dadc6efa"
INPUTS_SHA = "3672e07bd7ae96405a55a1c759b3f614afdeabd1aae7b5dfc6888d79c2005026"
DRIVER_SHA = "b0bc36c5be97848f697163859f09317c0b6a727f6112ea2caff9117287ec2d7e"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = HERE.with_name("nonlinear")
MANIFEST = HERE / "reference/manifest.json"
CODE = ("run.py", "fit_slsqp.py", "batch_controller.py", "aggregate.py",
        "evaluate.py", "provenance.py", "summaries.py")
VERSIONS = {"numpy": "2.5.2", "scipy": "1.18.1", "torch": "2.13.0", "mpmath": "1.3.0"}
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS"), "1")
PRE = tuple(x + "_before_test.json" for x in ("candidates", "screen", "selected", "regularization", "coverage"))
FINAL = ("results.json", "regularization_results.json", "coverage_results.json")
FIT_FILES = (*PRE, "protocol.json", "fit-prefix.jsonl", "probe-prefix.bin", "trace.npz", "fit-done.json")
EVAL_FILES = (*FINAL, "eval-done.json")
STAGE2 = ("adaptive_all", "fixed_hidden_budget", "adaptive_common_output")
STAGE3 = ("alternating_common_output", "alternating_fixed_hidden", "alternating_all", "frozen_output_budget")
COUNTS = {"pairs": 25, "common_restarts": 20, **dict.fromkeys(STAGE2, 16), **dict.fromkeys(STAGE3, 25)}
SCREENS = dict(zip(STAGE3, (0, 125, 125, 0)))
MODES = ("B2", "common", "common_budget", "independent", *STAGE2, *STAGE3)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_file(path):
    return path.is_file() and path.resolve() == path


def decode(data):
    def unique(entries):
        result = dict(entries)
        require(len(result) == len(entries), "Duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def read(path, expected=None):
    require(local_file(path), f"Missing or redirected input: {path}")
    data = path.read_bytes()
    require(expected is None or hashlib.sha256(data).hexdigest() == expected, f"Altered input: {path}")
    return decode(data)


def schedule():
    path = SOURCE / "jobs.txt"
    require(local_file(path) and sha(path) == JOBS_SHA, "Schedule digest mismatch")
    jobs = [(regime, int(seed)) for regime, seed in map(str.split, path.read_text().splitlines())]
    require(len(jobs) == 20 and len({s + off for _, s in jobs for off in (0, 100, 200)}) == 60,
            "Schedule or split collision")
    return jobs


def provenance():
    require(__debug__, "Assertions must be enabled")
    require(platform.python_version() == "3.12.4", "Expected Python 3.12.4")
    require({name: importlib.metadata.version(name) for name in VERSIONS} == VERSIONS,
            "Dependency version mismatch")
    manifest = read(MANIFEST)
    require(manifest["revision"] == REVISION and manifest["protocol_sha256"] == PLAN_SHA,
            "Reference manifest mismatch")
    frozen = manifest["immutable_inputs"]
    encoded = json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(encoded).hexdigest() == INPUTS_SHA, "Frozen input list mismatch")
    src = {p.relative_to(REPO).as_posix() for p in (REPO / "src").rglob("*")
           if p.is_file() or p.is_symlink()}
    require(src == {key for key in frozen if key.startswith("src/")},
            "Unexpected source files (use a fresh checkout without bytecode caches)")
    for key, digest in frozen.items():
        path = REPO / key
        require(path.is_relative_to(REPO) and ".." not in Path(key).parts
                and local_file(path) and sha(path) == digest, f"Immutable input mismatch: {key}")
    require(sha(SOURCE / "run.py") == DRIVER_SHA, "Archived driver digest mismatch")
    require(all(local_file(HERE / name) for name in CODE), "Missing or redirected package code")
    return dict(head=REVISION, protocol=PLAN_SHA, manifest_sha256=sha(MANIFEST), source=frozen,
                environment=dict(python=platform.python_version(), platform=platform.platform(),
                                 packages=VERSIONS, threads=THREADS),
                code={name: sha(HERE / name) for name in CODE})


def complete_status(path, jobs, current):
    state = read(path)
    require(state["complete"] is True and state["failure"] is None and state["provenance"] == current
            and len(state["jobs"]) == len(jobs)
            and {(r["regime"], r["seed"]) for r in state["jobs"]
                 if r["status"] == "completed" and r["exit_code"] == 0} == set(jobs),
            f"Incomplete or inconsistent phase: {path.name}")
    return state


def fit_snapshot(root, jobs, current, expected=None, check=lambda: None):
    require({p.name for p in root.glob("run_*")} == {f"run_{seed}" for _, seed in jobs},
            "Expected exactly 20 planned fit directories")
    names = {f"run_{seed}/{name}" for _, seed in jobs for name in FIT_FILES} | {"jobs.txt", "fit-status.json"}
    require(expected is None or set(expected) == names, "Seal has missing or extra fit files")
    files = {}
    for name in sorted(names):
        check()
        path = root / name
        require(local_file(path), f"Missing or redirected fit file: {name}")
        digest = sha(path)
        require(expected is None or digest == expected[name], f"Altered sealed fit file: {name}")
        files[name] = digest
    require(files["jobs.txt"] == JOBS_SHA, "Sealed schedule digest mismatch")
    complete_status(root / "fit-status.json", jobs, current)
    for regime, seed in jobs:
        folder = root / f"run_{seed}"
        if expected is None:
            require(not any(os.path.lexists(folder / name) for name in EVAL_FILES),
                    f"Evaluation output already present: {seed}")
        fit = read(folder / "fit-done.json")
        require((fit["regime"], fit["seed"], fit["fit_count"], fit["entrypoint_sha256"])
                == (regime, seed, 193, current["code"]["run.py"]), f"Wrong fit receipt: {seed}")
    return files


def eval_gate(root, approval, *, seal_sha=None, approval_sha=None, check=lambda: None):
    check()
    require(approval is not None and local_file(approval) and not approval.is_relative_to(root),
            "Explicit reviewer approval outside the run directory is required")
    seal = root / "seal.json"
    require(local_file(seal), "Missing or redirected seal")
    seal_bytes, approval_bytes = seal.read_bytes(), approval.read_bytes()
    seal_digest = hashlib.sha256(seal_bytes).hexdigest()
    approval_digest = hashlib.sha256(approval_bytes).hexdigest()
    require((seal_sha is None or seal_sha == seal_digest)
            and (approval_sha is None or approval_sha == approval_digest), "Seal or approval SHA mismatch")
    packet, approved = decode(seal_bytes), decode(approval_bytes)
    require(approved.get("verdict") == "GO" and approved.get("protocol_sha256") == PLAN_SHA
            and approved.get("seal_sha256") == seal_digest
            and isinstance(approved.get("reviewer"), str) and approved["reviewer"].strip()
            and isinstance(approved.get("review_report"), str) and approved["review_report"],
            "Reviewer approval does not match this seal and protocol")
    rel = Path(approved["review_report"])
    report = approval.parent / rel
    require(not rel.is_absolute() and ".." not in rel.parts and report != approval
            and not report.is_relative_to(root) and local_file(report)
            and sha(report) == approved.get("review_sha256"), "Reviewer report path or digest mismatch")
    jobs = schedule()
    current = provenance()
    require(packet["provenance"] == current and packet["jobs"] == [list(job) for job in jobs],
            "Sealed provenance or schedule mismatch")
    fit_snapshot(root, jobs, current, expected=packet["files"], check=check)
    require(sha(seal) == seal_digest and sha(approval) == approval_digest
            and sha(report) == approved["review_sha256"], "Review or seal changed during verification")
    check()
    return packet, seal_digest, approval_digest


def evaluation_inputs(root, jobs, gate):
    packet, seal_sha, approval_sha = gate
    status = root / "eval-status.json"
    state = complete_status(status, jobs, packet["provenance"])
    require((state["seal_sha256"], state["approval_sha256"]) == (seal_sha, approval_sha),
            "Wrong evaluation batch receipt")
    evaluated = {status: sha(status)}
    for regime, seed in jobs:
        folder = root / f"run_{seed}"
        receipt = folder / "eval-done.json"
        done = read(receipt)
        require((done["regime"], done["seed"], done["seal_sha256"], done["approval_sha256"])
                == (regime, seed, seal_sha, approval_sha), f"Wrong evaluation receipt: {seed}")
        evaluated[receipt] = sha(receipt)
        for name in FINAL:
            path = folder / name
            require(local_file(path), f"Missing or redirected evaluation output: {path}")
            evaluated[path] = sha(path)
            require(evaluated[path] == done["files"][name], f"Altered evaluation output: {path}")
    return evaluated


def load_complete(root, jobs, covered, evaluated):
    inputs = {}
    for regime, seed in jobs:
        folder = root / f"run_{seed}"
        snapshots = {name: read(folder / name, covered[f"run_{seed}/{name}"]) for name in PRE}
        snapshots.update({name: read(folder / name, evaluated[folder / name]) for name in FINAL})
        for name in FINAL:
            row = snapshots[name]
            require((row["regime"], row["seed"]) == (regime, seed), f"Wrong result identity: {folder}/{name}")
        for file, expected in ((PRE[0], COUNTS), (PRE[1], SCREENS)):
            rows = snapshots[file]
            require(rows.keys() == expected.keys() and all(len(rows[k]) == n for k, n in expected.items()),
                    f"Wrong stage counts: {folder}/{file}")
        selected = snapshots[PRE[2]]
        require(set(selected) == set(MODES), f"Missing saved model: {seed}")
        inputs[(regime, seed)] = snapshots
    return inputs
