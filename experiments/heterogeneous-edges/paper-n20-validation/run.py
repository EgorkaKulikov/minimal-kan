#!/usr/bin/env python3
"""Frozen n=20 validation scan; does not evaluate data without explicit run arguments."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import threading

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments/_support"))


def encoded(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save_json(path, data):
    with path.open("xb") as stream:
        stream.write(encoded(data) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New raw-output directory")
    args = parser.parse_args()
    from common import (check_sources, source_identity, new_output, read, runner_revision,
                        wrapper_inputs, guard_wrapper_inputs)
    root = check_sources(HERE)
    frozen_source = source_identity(HERE)
    frozen_wrapper = wrapper_inputs(HERE)
    p = read(HERE / 'config.json')
    plan = {'protocol_sha256': digest((HERE / 'config.json').read_bytes())}
    args.output = new_output(args.output, root)
    started = time.monotonic()

    def timeout(_signum, _frame):
        raise TimeoutError("Frozen 1200-second wall-clock budget exhausted")

    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 1199)
    hard_stop = threading.Timer(1200, lambda: os.kill(os.getpid(), signal.SIGKILL))
    hard_stop.daemon = True
    hard_stop.start()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(root / "src"), str(root / "bench/src")]
    import numpy as np
    import torch
    from minimal_kan_bench.suites.layers_e import _edges as edges
    from minimal_kan_bench.suites.layers_e._targets import make_targets
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    env = {"protocol_sha256": plan["protocol_sha256"], "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "source_commit": p["source_commit"], "source_fingerprints_verified": True,
           "python": sys.version, "executable": sys.executable,
           "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
           "runtime_source_identity": frozen_source,
           "public_runner_revision": runner_revision(root),
           "public_wrapper_inputs": frozen_wrapper}
    save_json(args.output / "environment.json", env)

    def tensor_hash(tensor):
        value = tensor.detach().cpu().contiguous().numpy()
        return digest(encoded({"dtype": str(value.dtype), "shape": list(value.shape)}) + value.tobytes())

    def save_arrays(name, **arrays):
        path = args.output / name
        with path.open("xb") as stream:
            np.savez_compressed(stream, **{k: v.detach().cpu().numpy() for k, v in arrays.items()})
            stream.flush()
            os.fsync(stream.fileno())
        return digest(path.read_bytes())

    target = make_targets()["mix2"]
    n = 20
    specs = edges.candidates([1, 2, 3, 4], [1, 2, 3, 4])
    assert [list(s) for s in specs] == p["candidates"]
    fit = edges.sample(2, 6000, 20240101)
    val = edges.sample(2, 6000, 20240102)
    yf, yv = target(fit), target(val)
    assert all(t.dtype == torch.float64 and bool(torch.isfinite(t).all()) for t in (fit, val, yf, yv))
    data_hashes = {"fit": tensor_hash(fit), "validation": tensor_hash(val),
                   "target_fit": tensor_hash(yf), "target_validation": tensor_hash(yv)}
    save_arrays("fit-validation.npz", x_fit=fit, x_validation=val, y_fit=yf, y_validation=yv)
    gates = []
    for spec in specs:
        ok, reasons = edges._gate(*spec, n)
        gates.append({"spec": list(spec), "ok": ok, "reasons": list(reasons)})
    save_json(args.output / "gates.json", gates)
    if not all(g["ok"] for g in gates):
        raise RuntimeError("An edge was rejected; no repaired/substituted candidate is permitted")
    rows = []
    best = {"independent": None, "common": None}
    best_errors = {"independent": float("inf"), "common": float("inf")}
    with torch.no_grad():
        for i, left in enumerate(specs):
            for j, right in enumerate(specs):
                k = len(rows)
                pair = [left, right]
                matrix, ok, cols = edges.design(pair, n, fit)
                mv, okv, colsv = edges.design(pair, n, val)
                assert ok and okv and cols == colsv == 44
                assert matrix.shape == mv.shape == (6000, 44)
                assert bool(torch.isfinite(matrix).all() and torch.isfinite(mv).all())
                solved = torch.linalg.lstsq(matrix, yf.unsqueeze(-1), driver="gelsd")
                coef = solved.solution.squeeze(-1)
                predicted = mv @ coef
                error = float(torch.linalg.vector_norm(predicted-yv) / torch.linalg.vector_norm(yv))
                assert np.isfinite(error) and bool(torch.isfinite(coef).all())
                record = {"index": k, "candidate_indices": [i, j], "specs": [list(left), list(right)],
                          "validation_rel_l2": error, "rank": int(solved.rank), "n_coefficients": cols,
                          "coefficients": coef.tolist(), "singular_values": solved.singular_values.tolist(),
                          "fit_design_sha256": tensor_hash(matrix), "validation_design_sha256": tensor_hash(mv),
                          "gate_ok": True, "same_data": data_hashes}
                record["raw_sha256"] = save_arrays(f"candidate-{k:02d}.npz", coefficients=coef,
                                                    validation_predictions=predicted,
                                                    singular_values=solved.singular_values)
                save_json(args.output / f"candidate-{k:02d}.json", record)
                rows.append(record)
                for kind in ("independent", "common"):
                    if (kind == "independent" or i == j) and error < best_errors[kind]:
                        best[kind], best_errors[kind] = k, error
                print(json.dumps({"scanned": len(rows), "validation_rel_l2": error}), flush=True)
    assert len(rows) == 81 and sum(r["candidate_indices"][0] == r["candidate_indices"][1] for r in rows) == 9
    assert best_errors["independent"] <= best_errors["common"]
    save_json(args.output / "validation-scan.json", {"rows": rows, "data_hashes": data_hashes})
    selected = {"protocol_sha256": plan["protocol_sha256"],
                "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "test_generated": False, "winners": {name: rows[index] for name, index in best.items()}}
    selected_path = args.output / "selected-before-test.json"
    save_json(selected_path, selected)
    selected_hash = digest(selected_path.read_bytes())
    frozen = json.loads(selected_path.read_text())
    # The test sample and its target first become available after durable selection.
    test = edges.sample(2, 20000, 20240103)
    yt = target(test)
    raw_test = {"x_test": test, "y_test": yt}
    evaluation = {}
    with torch.no_grad():
        for name, winner in frozen["winners"].items():
            c = torch.tensor(winner["coefficients"], dtype=torch.float64)
            matrix, ok, cols = edges.design([tuple(s) for s in winner["specs"]], n, test)
            assert ok and cols == 44 and matrix.shape == (20000, 44)
            predicted = matrix @ c
            assert bool(torch.isfinite(predicted).all())
            raw_test[f"prediction_{name}"] = predicted
            raw_test[f"coefficients_{name}"] = c
            evaluation[name] = {"selected_index": winner["index"], "specs": winner["specs"],
                                "validation_rel_l2": winner["validation_rel_l2"],
                                "test_rel_l2": float(torch.linalg.vector_norm(predicted-yt)/torch.linalg.vector_norm(yt)),
                                "test_evaluations": 1, "refit_after_selection": False}
    assert digest(selected_path.read_bytes()) == selected_hash
    if source_identity(HERE) != frozen_source:
        raise RuntimeError('Numerical sources changed during fresh fitting')
    guard_wrapper_inputs(HERE, frozen_wrapper)
    raw_hash = save_arrays("test-raw.npz", **raw_test)
    save_json(args.output / "result.json", {"status": "RAW_UNVALIDATED", "evaluation": evaluation,
              "protocol_sha256": plan["protocol_sha256"], "selected_before_test_sha256": selected_hash,
              "public_wrapper_inputs": frozen_wrapper, "runtime_source_identity": frozen_source,
              "test_points_sha256": tensor_hash(test), "test_target_sha256": tensor_hash(yt),
              "raw_test_sha256": raw_hash, "seconds": time.monotonic()-started,
              "test_selection": False, "receipt": None,
              "limitation": "Fresh numerical results require independent verification; historical acceptance does not transfer."})
    save_json(args.output / "output-hashes.json", {f.name: digest(f.read_bytes())
              for f in sorted(args.output.iterdir()) if f.is_file()})
    signal.setitimer(signal.ITIMER_REAL, 0)
    hard_stop.cancel()
    print("RAW_UNVALIDATED: complete; independent verification required", flush=True)


if __name__ == "__main__":
    main()
