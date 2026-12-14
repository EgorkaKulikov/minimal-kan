"""Extract Table 6, Figure 5 and prose metrics from a complete sealed R41 series."""

import argparse
import csv
import json
import os
from pathlib import Path

from provenance import (
    HERE, REPO, REVISION, STAGE3, THREADS, eval_gate, evaluation_inputs,
    load_complete, require, schedule, sha,
)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--seal-sha", required=True, help="Pre-test SHA-256 recorded by the reviewer")
    args = parser.parse_args()
    root = args.run_dir.resolve(strict=True)
    out = args.out_dir.resolve()
    approval = args.approval.absolute()
    require(not os.path.lexists(args.out_dir) and not out.is_relative_to(root)
            and not out.is_relative_to(HERE), "Output must be new and outside the run and package")
    jobs = schedule()
    gate = eval_gate(root, approval, seal_sha=args.seal_sha)
    packet, seal_sha, approval_sha = gate
    evaluation = evaluation_inputs(root, jobs, gate)
    inputs = load_complete(root, jobs, packet["files"], evaluation)

    # The numerical evaluator is loaded only after both the fit and evaluation checks pass.
    os.environ.update(THREADS)
    import numpy as np
    from evaluate import reevaluate
    from summaries import REGIMES, summaries

    rows, axis, grids = reevaluate(REPO, inputs)
    table, prose = summaries(rows, inputs, grids)
    require(len(rows) == 1100 and len(table) == 8 and grids.shape == (2, 4, 201, 201)
            and np.isfinite(grids).all(), "Unexpected aggregation coverage")
    require(eval_gate(root, approval, seal_sha=seal_sha, approval_sha=approval_sha) == gate
            and evaluation_inputs(root, jobs, gate) == evaluation, "Input changed during postprocessing")
    out.mkdir()
    csv_rows(out / "table-6.csv", table)  # All four statistics are in units of 1e-3.
    csv_rows(out / "reevaluated.csv", rows)
    np.savez_compressed(out / "figure-5.npz", x1=axis, x2=axis, regimes=REGIMES, modes=STAGE3,
                        median_absolute_error=grids)
    dump(out / "numeric-prose.json", prose)
    dump(out / "provenance.json", dict(revision=REVISION, seal_sha256=seal_sha,
                                     approval_sha256=approval_sha, inputs=packet["provenance"],
                                     sealed_files=len(packet["files"]), evaluation_files=len(evaluation),
                                     job_count=len(jobs), candidate_records=3860, screen_records=5000,
                                     reevaluated_rows=len(rows), numerical_verdict=None))
    with (out / "outputs.sha256").open("x", encoding="utf-8") as stream:
        for path in sorted(p for p in out.iterdir() if p.name != "outputs.sha256"):
            stream.write(f"{sha(path)}  {path.name}\n")


if __name__ == "__main__":
    main()
