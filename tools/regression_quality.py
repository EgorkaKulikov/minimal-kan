"""Library regression gates: coverage, cross-revision probes and curated mutation smoke."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"


def coverage_gate(path):
    totals = json.loads(path.read_text())["totals"]
    for label, covered, total, minimum in (
        ("statements", "covered_lines", "num_statements", 95),
        ("branches", "covered_branches", "num_branches", 90),
    ):
        if totals[total] <= 0:
            raise SystemExit(f"Coverage report has no {label}")
        pct = 100 * totals[covered] / totals[total]
        print(f"{label}: {pct:.2f}% (minimum {minimum}%)", flush=True)
        if pct < minimum:
            raise SystemExit(f"Coverage gate failed: {label}")


def env_for(src, bench_src=None):
    paths = [str(src.resolve())]
    if bench_src is not None:
        paths.append(str(bench_src.resolve()))
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths), OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")


def probe(src, performance):
    import minimal_kan
    from minimal_kan import basis as B, fit as F, nn as N
    import torch

    if not Path(minimal_kan.__file__).resolve().is_relative_to(src.resolve()):
        raise RuntimeError(f"Wrong source imported: {minimal_kan.__file__}, expected {src}")
    torch.set_num_threads(1)
    dt = torch.float64
    out = {}
    if performance:
        import resource

        for n in (32, 256):
            layer = N.KANLayer(8, 8, N.EdgeSpec(B.LocalTrig(1.3), n=n))
            layer.reset_parameters(torch.Generator().manual_seed(17))
            x = torch.linspace(-.9, .9, 4096, dtype=dt).reshape(512, 8).requires_grad_()
            def step():
                layer.zero_grad(set_to_none=True)
                x.grad = None
                layer(x).square().mean().backward()
            for _ in range(5):
                step()
            samples = []
            for _ in range(7):
                start = time.perf_counter()
                for _ in range(10):
                    step()
                samples.append((time.perf_counter()-start)/10)
            out[f"train_n{n}"] = statistics.median(samples)
        # ru_maxrss is KiB on Linux and bytes on macOS. This is process peak RSS,
        # including interpreter and torch, not an exact tensor allocation metric.
        out["rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
        return out
    nodes = torch.tensor([-1., -.71, -.16, .22, .53, 1.], dtype=dt)
    t = torch.linspace(-.97, .97, 67, dtype=dt)
    for name, gen in [("B", B.Poly()), ("T", B.LocalTrig(1.3)), ("H", B.LocalHyp(.8)),
                      ("EP", B.ExpPair(.7, 1.9)), ("TE", B.TExp(12.)), ("ET", B.ExpTrig(.4, 1.4))]:
        b = B.MinimalSplineBasis(nodes, gen)
        c = torch.sin(torch.arange(b.n_basis, dtype=dt)*.73)
        for d in (0, 1, 2):
            out[f"{name}.basis{d}"] = b.dense(t, d).tolist()
        for kind in ("theta", "interp", "nodes", "schoenberg"):
            qi = F.make_qi(kind, b)
            out[f"{name}.qi.{kind}"] = (b.dense(t) @ qi.apply(torch.cos(3*qi.points()))).tolist()
        coef, residual = F.fit_edge(b, t, torch.sin(4*t), weights=1+t*t)
        out[f"{name}.fit"] = (b.dense(t) @ coef).tolist()
        out[f"{name}.residual"] = residual
        new = torch.cat([nodes, (nodes[:-1]+nodes[1:])/2]).sort().values
        refined_c, refined = F.refine(b, c, new, return_basis=True)
        out[f"{name}.refine"] = (refined.dense(t) @ refined_c).tolist()
    for param in ("coef", "nodal"):
        gen = B.LocalTrig(1.3, trainable=True)
        layer = N.KANLayer(2, 2, N.EdgeSpec(gen, nodes=nodes, param=param), base="silu")
        layer.init_from_function([[lambda z: .3*torch.sin(2*z), lambda z: z*z],
                                  [lambda z: .2*z, lambda z: torch.cos(3*z)]])
        with torch.no_grad():
            layer.w_base.copy_(torch.tensor([[.2, -.1], [.4, .3]], dtype=dt))
        x = torch.stack([t, t.flip(0)], -1).requires_grad_()
        y = layer(x)
        gx, gs = torch.autograd.grad(y.square().mean(), (x, gen.gamma))
        out[f"{param}.forward"] = y.detach().tolist()
        out[f"{param}.input_grad"] = gx.tolist()
        out[f"{param}.shape_grad"] = gs.tolist()
        for d in (1, 2):
            out[f"{param}.derivative{d}"] = layer.derivative(x, d).detach().tolist()
    return out


def run_probe(src, performance=False):
    cmd = [sys.executable, str(Path(__file__).resolve()), "_probe", str(src.resolve())]
    if performance:
        cmd.append("--performance")
    return json.loads(subprocess.check_output(cmd, env=env_for(src), cwd=ROOT, text=True, timeout=120))


def compare(base, performance):
    import numpy as np

    before, after = run_probe(base), run_probe(SOURCE)
    if before.keys() != after.keys():
        raise SystemExit("Differential probe keys changed")
    for key in before:
        a, b = np.asarray(before[key]), np.asarray(after[key])
        if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise SystemExit(f"Invalid differential output: {key}")
        np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10, err_msg=key)
    print(f"Differential: {len(before)} output groups agree", flush=True)
    if performance:
        # Alternate order to reduce thermal/load bias; compare medians of three processes.
        a_runs, b_runs = [], []
        for i in range(3):
            for src, runs in ((base, a_runs), (SOURCE, b_runs))[::1 if i % 2 == 0 else -1]:
                runs.append(run_probe(src, True))
        for key in a_runs[0]:
            a = statistics.median(r[key] for r in a_runs)
            b = statistics.median(r[key] for r in b_runs)
            print(f"{key}: {a:.5g} -> {b:.5g} ({b/a:.2f}x)", flush=True)
            limit = 1.5*a+128 if key == "rss_mib" else 2.5*a+.001
            if b > limit:
                raise SystemExit(f"Coarse performance regression: {key} ({b:.5g} > {limit:.5g})")


MUTANTS = (
    ("partition", "basis/spline.py", "- wk - wm2", "- wk + wm2", "tests/library/test_generated_properties.py::test_generated_basis_against_definition_and_refinement[B-7]"),
    ("derivative_sign", "basis/spline.py", "* (-1.0) ** deriv", "* 1.0", "tests/library/test_generated_properties.py::test_generated_basis_against_definition_and_refinement[B-7]"),
    ("unweighted_fit", "fit/lsq.py", "s = np.sqrt(_np(weights).reshape(-1))", "s = np.ones_like(_np(weights).reshape(-1))", "tests/library/fit/test_fit_refactor_contracts.py::test_weighted_fit_ignores_zero_weight_outlier"),
    ("edge_index", "nn/_ops.py", "* N\n    return", "* 0\n    return", "tests/library/nn/test_nn_refactor_contracts.py::test_sparse_layer_matches_dense_contraction_and_backward"),
    ("silu_second", "nn/_ops.py", "2 + x * (1 - 2 * s)", "2 - x * (1 - 2 * s)", "tests/library/nn/test_nn_refactor_contracts.py::test_heterogeneous_layer_matches_analytic_edges"),
)


BENCH_MUTANTS = (
    ("prediction_shape", "metrics.py", "if out.shape != like.shape:", "if False:", "bench/tests/test_metric_shape_contract.py::test_incompatible_predictions_fail_instead_of_broadcasting"),
    ("equivalence_coverage", "stats.py", 'ci["coverage"] >= 0.95 and ', "", "bench/tests/test_stats_confidence_contract.py::test_insufficient_confidence_cannot_establish_equivalence"),
    ("batch_seed", "runner.py", 'payload["batch_seeds"] = d["seeds"]["batch"]', "pass", "bench/tests/test_runner_config_identity.py::test_changed_singleton_batch_seed_restarts_jobs"),
    ("stop_split", "training.py", 'math.sqrt(lv) if stop_metric == "train" else _rmse(model, best.data[sx], best.data[sy])', "math.sqrt(lv)", "bench/tests/test_training_stop_contract.py::test_every_step_stops_on_requested_split"),
    ("last_forecast", "suites/forecasting_e/_external.py", "number, scores[-1]", "number, scores[0]", "bench/tests/test_forecasting_integrity.py::test_final_invalid_metrics_are_not_replaced_by_earlier_valid_metrics"),
    ("invalid_selection", "suites/continual_e/_select.py", "if np.isfinite(v)]", "]", "bench/tests/test_continual_integrity.py::test_no_hyperparameter_selected_when_every_candidate_fails"),
)


def mutation_smoke():
    # Work on a fresh copy per mutation: no edits to the worktree, no stale pyc.
    def run(src, bench_src, test, xml):
        # Use the copied packages on PYTHONPATH, not the checkout bench from pytest config.
        p = subprocess.run([sys.executable, "-m", "pytest", "-o", "pythonpath=", "-q",
                            "--maxfail=1", "--junitxml", str(xml), test],
                           cwd=ROOT, env=env_for(src, bench_src), capture_output=True, text=True, timeout=120)
        if not xml.exists():
            raise RuntimeError(p.stdout + p.stderr)
        report = ET.parse(xml)
        return (p, len(report.findall(".//failure")), len(report.findall(".//error")),
                len(report.findall(".//skipped")), len(report.findall(".//testcase")))
    for package, mutants in (("minimal_kan", MUTANTS), ("minimal_kan_bench", BENCH_MUTANTS)):
        for name, rel, old, new, test in mutants:
            with tempfile.TemporaryDirectory(prefix="kan-mutant-") as tmp:
                tmp = Path(tmp)
                src, bench_src = tmp / "src", tmp / "bench/src"
                shutil.copyfile(ROOT / "pyproject.toml", tmp / "pyproject.toml")
                ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
                shutil.copytree(SOURCE, src, ignore=ignore)
                shutil.copytree(ROOT / "bench/src", bench_src, ignore=ignore)
                target = (src if package == "minimal_kan" else bench_src) / package / rel
                original = target.read_text()
                if original.count(old) != 1:
                    raise RuntimeError(f"Update mutation anchor: {name} ({rel})")
                p, failures, errors, skipped, count = run(src, bench_src, test, tmp / "baseline.xml")
                if p.returncode or failures or errors or skipped or not count:
                    raise RuntimeError(f"Baseline failed for {name}:\n{p.stdout}\n{p.stderr}")
                target.write_text(original.replace(old, new, 1))
                p, failures, errors, _, _ = run(src, bench_src, test, tmp / "mutant.xml")
                if p.returncode != 1 or not failures or errors:
                    raise SystemExit(f"Mutant survived or infrastructure failed: {name}\n{p.stdout}\n{p.stderr}")
                print(f"Killed {name}: {failures} failing tests", flush=True)
    total = len(MUTANTS) + len(BENCH_MUTANTS)
    print(f"Killed {total}/{total} curated mutants")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("coverage").add_argument("report", type=Path)
    for command in ("compare", "_probe"):
        p = sub.add_parser(command)
        p.add_argument("src", type=Path, help="base or probe revision's src directory")
        p.add_argument("--performance", action="store_true")
    sub.add_parser("mutate")
    args = parser.parse_args()
    if args.command == "coverage":
        coverage_gate(args.report)
    elif args.command == "compare":
        compare(args.src, args.performance)
    elif args.command == "mutate":
        mutation_smoke()
    else:
        print(json.dumps(probe(args.src, args.performance), allow_nan=False))


if __name__ == "__main__":
    main()
