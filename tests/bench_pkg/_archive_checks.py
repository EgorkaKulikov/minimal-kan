"""Compare regenerated experiment outputs with archived references."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from minimal_kan_bench.compare import rel_diff

GENERATED_PREFIX = "% GENERATED"

#: secondary late-trajectory fields (rule 3b): listed, not compared
TRAINING_FIELDS = (r"_final$", r"(^|\.)best_epoch$", r"(^|\.)best_upto(\.|$)", r"_at_cap$",
                   r"(^|\.)best_at$", r"(^|\.)lbfgs_(iters|evals)$", r"(^|\.)starts(\[|$)")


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
