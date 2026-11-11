"""Shared tools for porting a former experiment onto the bench package.

Every port does the same chores: read the former raw files in place, compare regenerated tables with the
stored ones, classify the differences of a resample by the migration rules, run the trajectory-sensitivity
check against the former code, and write ``MIGRATION.md``.  This module holds one copy of each so that a
port only writes what is specific to its experiment.  The rules themselves (criterion 1 / 2, rules 3, 3a,
3b, 3v, 3g) are those of the migration brief; nothing here relaxes them.

Public functions:
    legacy_raw(path_or_glob, root=None)          -> list of records / parsed JSON objects
    compare_tables(new_dir, old_dir, names=None) -> list of differing tables (``% GENERATED`` skipped)
    sensitivity_check(run_old, run_new, jobs, perturbs=DEFAULT_PERTURBS, margin=10) -> dict, verdict
    classify_diffs(report, below=1e-12, rank_deficient=(), training_fields=(), stable_frames=()) -> dict
    write_migration_md(path, **sections)         -> str (the text written)
"""
from __future__ import annotations

import glob as _glob
import json
import math
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .compare import rel_diff

__all__ = ["legacy_raw", "compare_tables", "sensitivity_check", "classify_diffs", "write_migration_md",
           "GENERATED_PREFIX", "TRAINING_FIELDS", "DEFAULT_PERTURBS"]

GENERATED_PREFIX = "% GENERATED"

#: secondary late-trajectory fields (rule 3b): listed, not compared
TRAINING_FIELDS = (r"_final$", r"(^|\.)best_epoch$", r"(^|\.)best_upto(\.|$)", r"_at_cap$",
                   r"(^|\.)best_at$", r"(^|\.)lbfgs_(iters|evals)$", r"(^|\.)starts(\[|$)")


# --------------------------------------------------------------------------- reading former raw files
def _read_one(path: str) -> List[Any]:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith(".jsonl"):
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    obj = json.loads(text)
    return obj if isinstance(obj, list) else [obj]


def legacy_raw(path_or_glob: str | Sequence[str], root: Optional[str] = None) -> List[Any]:
    """Read former raw files in place (json or jsonl); a glob or a list of paths/globs is allowed.

    Relative paths are resolved against ``root`` (default: the current directory).  Files are read in
    sorted order; a pattern that matches nothing raises ``FileNotFoundError`` (a silent empty read
    would turn criterion 1 into a comparison of nothing)."""
    pats = [path_or_glob] if isinstance(path_or_glob, str) else list(path_or_glob)
    out: List[Any] = []
    for p in pats:
        full = p if os.path.isabs(p) or root is None else os.path.join(root, p)
        files = sorted(_glob.glob(full))
        if not files:
            raise FileNotFoundError(f"no former raw file matches {full!r}")
        for f in files:
            out.extend(_read_one(f))
    return out


# --------------------------------------------------------------------------- criterion 1: tables
def _body(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    first, sep, rest = text.partition("\n")
    return rest if first.startswith(GENERATED_PREFIX) else text


def compare_tables(new_dir: str, old_dir: str, names: Optional[Iterable[str]] = None,
                   suffixes: Sequence[str] = (".tex", ".md")) -> List[Dict[str, Any]]:
    """Compare regenerated tables with the stored ones byte for byte, skipping a leading
    ``% GENERATED`` line in either file.  ``names`` default: every table file of ``old_dir``.

    Returns one entry per table that is missing or differs (empty list = criterion 1 holds for tables);
    an entry carries the first differing line number and both lines."""
    if names is None:
        names = sorted(n for n in os.listdir(old_dir) if n.endswith(tuple(suffixes)))
    out: List[Dict[str, Any]] = []
    for n in names:
        a, b = os.path.join(old_dir, n), os.path.join(new_dir, n)
        if not os.path.exists(b) or not os.path.exists(a):
            out.append({"table": n, "kind": "missing", "in": "new" if not os.path.exists(b) else "old"})
            continue
        la, lb = _body(a).splitlines(), _body(b).splitlines()
        if la == lb:
            continue
        i = next((k for k, (x, y) in enumerate(zip(la, lb)) if x != y), min(len(la), len(lb)))
        out.append({"table": n, "kind": "differs", "line": i + 1,
                    "old": la[i] if i < len(la) else None, "new": lb[i] if i < len(lb) else None})
    return out


# --------------------------------------------------------------------------- rule 3g: sensitivity
#: default perturbations of the former code's initial weights (rule 3g): three scales, both signs
DEFAULT_PERTURBS = (2.0 ** -52, -2.0 ** -52, 2.0 ** -50, -2.0 ** -50, 2.0 ** -48, -2.0 ** -48)


def sensitivity_check(run_old: Callable[[Any, float], float], run_new: Callable[[Any], float],
                      jobs: Sequence[Any], perturb: Optional[float] = None,
                      stored: Optional[Callable[[Any], float]] = None,
                      key: Callable[[Any], str] = str,
                      perturbs: Optional[Sequence[float]] = None,
                      margin: float = 10.0) -> Dict[str, Any]:
    """Trajectory-sensitivity check (rule 3g) over SEVERAL perturbations.

    ``run_old(job, eps)`` runs the FORMER code with the initial weights multiplied by ``(1 + eps)``
    (``eps = 0``: unperturbed); ``run_new(job)`` runs the port; ``stored(job)`` (optional) returns the
    stored value.  Each job is run under every perturbation of ``perturbs`` (default
    ``DEFAULT_PERTURBS``: 2^-52, 2^-50, 2^-48 with both signs; an explicit ``perturb`` is added to the
    set).  One perturbation alone is not enough: a single eps can land on a small shift by chance while
    its neighbours move the value by O(1) (seen on T-ML-10), so the check uses the MAXIMUM shift.

    For each job the relative shifts old-vs-stored, old*(1+eps)-vs-old (every eps, and their maximum)
    and new-vs-old are tabulated.  Verdict:
      * ``former code not reproduced`` — the unperturbed former code does not give the stored value
        (rel > 1e-12): the check is invalid, fix the replay of the former code first;
      * ``chaotic`` — for every job the port shift is below 1e-12 or at most ``margin`` times the
        maximum perturbation shift: the difference is rounding growth along the trajectory;
      * ``port defect`` — some job moves more under the port than ``margin`` times the largest shift
        any perturbation produces.
    """
    eps_set: List[float] = list(DEFAULT_PERTURBS if perturbs is None else perturbs)
    if perturb is not None and perturb not in eps_set:
        eps_set.append(perturb)
    if not eps_set:
        raise ValueError("sensitivity_check needs at least one perturbation")
    rows, bad, unreproduced = [], [], []
    for j in jobs:
        o0 = float(run_old(j, 0.0))
        shifts: Dict[float, float] = {}
        values: Dict[float, float] = {}
        for e in eps_set:
            values[e] = float(run_old(j, e))
            shifts[e] = rel_diff(values[e], o0)
        e_max = max(eps_set, key=lambda e: shifts[e])
        nw = float(run_new(j))
        st = float(stored(j)) if stored is not None else None
        r_rep = rel_diff(o0, st) if st is not None else 0.0
        r_pert, r_port = shifts[e_max], rel_diff(nw, o0)
        rows.append({"job": key(j), "stored": st, "old": o0, "old_perturbed": values[e_max],
                     "eps_max": e_max, "new": nw, "rel_old_vs_stored": r_rep,
                     "rel_perturbation": r_pert, "rel_perturbation_min": min(shifts.values()),
                     "rel_perturbations": {repr(e): shifts[e] for e in eps_set}, "rel_port": r_port})
        if r_rep > 1e-12:
            unreproduced.append(key(j))
        if r_port > 1e-12 and r_port > margin * max(r_pert, 1e-16):
            bad.append(key(j))
    verdict = ("former code not reproduced" if unreproduced else "port defect" if bad else "chaotic")
    return {"rows": rows, "verdict": verdict, "perturb": perturb if perturb is not None else 2.0 ** -50,
            "perturbs": eps_set, "margin": margin, "unreproduced": unreproduced,
            "beyond_perturbation": bad}


# --------------------------------------------------------------------------- criterion 2: classify
def _match(pats: Sequence[str], path: str) -> bool:
    return any(re.search(p, path) for p in pats)


def classify_diffs(report: Dict[str, Any], below: float = 1e-12, rank_deficient: Iterable[str] = (),
                   training_fields: Sequence[str] = (), stable_frames: Iterable[str] = (),
                   reported_rtol: float = 1e-5) -> Dict[str, Any]:
    """Sort the differences of a ``compare_records`` report by the migration rules.

    Buckets (each difference lands in the first that applies):
      ``secondary``      — path matches ``training_fields`` (rule 3b: listed, not compared);
      ``machine_level``  — both values below ``below`` in absolute value (rule 3a: by outcomes);
      ``rank_deficient`` — the cell is listed in ``rank_deficient`` (rule 3: by outcomes);
      ``reported_ok``    — a number within ``reported_rtol`` (rule 3b, training: reported at 1e-5);
      ``stable_frames``  — the cell is listed in ``stable_frames`` (rule 3v, needs the former-code proof);
      ``open``           — everything else: needs a decision, or rule 3g with a sensitivity check;
      ``structural``     — status / missing / length / non-numeric differences: always open.
    ``ok`` is True when ``open`` and ``structural`` are empty and nothing is unmatched."""
    rd, sf = set(rank_deficient), set(stable_frames)
    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in (
        "secondary", "machine_level", "rank_deficient", "reported_ok", "stable_frames", "open", "structural")}
    for d in report.get("diffs", []):
        path, cell = str(d.get("path", "")), d.get("cell")
        if d.get("kind") != "number":
            if training_fields and _match(training_fields, path):
                buckets["secondary"].append(d)
            else:
                buckets["structural"].append(d)
            continue
        a, b = float(d["a"]), float(d["b"])
        if training_fields and _match(training_fields, path):
            buckets["secondary"].append(d)
        elif abs(a) < below and abs(b) < below:
            buckets["machine_level"].append(d)
        elif cell in rd:
            buckets["rank_deficient"].append(d)
        elif d.get("rel", rel_diff(a, b)) <= reported_rtol and training_fields:
            buckets["reported_ok"].append(d)
        elif cell in sf:
            buckets["stable_frames"].append(d)
        else:
            buckets["open"].append(d)
    counts = {k: len(v) for k, v in buckets.items()}
    open_max = max((float(d.get("rel", 0.0)) for d in buckets["open"]), default=0.0)
    return {"buckets": buckets, "counts": counts, "open_max_rel": open_max,
            "unmatched": list(report.get("unmatched", [])),
            "ok": not buckets["open"] and not buckets["structural"] and not report.get("unmatched")}


# --------------------------------------------------------------------------- MIGRATION.md
def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.3g}"
    return "" if x is None else str(x)


def _table(rows: Sequence[Dict[str, Any]], cols: Sequence[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |\n" for r in rows)


def write_migration_md(path: str, *, experiment: str, alias: str, source: str,
                       criterion1: str, criterion2_rows: Sequence[Dict[str, Any]] = (),
                       criterion2_cols: Sequence[str] = ("part", "records", "beyond", "max_rel"),
                       criterion2_note: str = "", rules: Sequence[str] = (),
                       sensitivity: Optional[Dict[str, Any]] = None, decision: str = "",
                       text_consequence: str = "") -> str:
    """Write ``MIGRATION.md`` with the standard sections and return its text.

    Sections: header (experiment, alias, former source), Criterion 1, Criterion 2 (table + note),
    Rules applied (bullets), Sensitivity check (table from ``sensitivity_check``, if given),
    Decision, Text consequence.  Empty optional sections are written as "none"."""
    parts = [f"# Migration of {alias} -> experiments/{experiment}\n",
             f"Former source: `{source}`.\n",
             "## Criterion 1: analysis of the stored raw data\n", criterion1.strip() + "\n",
             "## Criterion 2: resample\n"]
    parts.append(_table(criterion2_rows, criterion2_cols) if criterion2_rows else "none\n")
    if criterion2_note:
        parts.append("\n" + criterion2_note.strip() + "\n")
    parts.append("\n## Rules applied\n")
    parts.append("".join(f"- {r}\n" for r in rules) if rules else "none\n")
    if sensitivity:
        eps = sensitivity.get("perturbs") or [sensitivity.get("perturb", 2.0 ** -50)]
        parts.append("\n## Sensitivity check (rule 3g)\n")
        parts.append(f"Former code with initial weights x(1+eps), eps in {{{', '.join(f'{e:.3g}' for e in eps)}}}; "
                     f"chaotic if the port shift is at most {sensitivity.get('margin', 10.0):g}x the maximum "
                     "shift over all eps.\n\n")
        parts.append(_table(sensitivity.get("rows", []),
                            ("job", "stored", "old", "new", "rel_perturbation_min", "rel_perturbation",
                             "rel_port")))
        parts.append(f"\nVerdict: **{sensitivity.get('verdict')}**.\n")
    parts.append("\n## Decision\n" + (decision.strip() or "none") + "\n")
    parts.append("\n## Text consequence\n" + (text_consequence.strip() or "none") + "\n")
    text = "\n".join(p.rstrip("\n") for p in parts) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text
