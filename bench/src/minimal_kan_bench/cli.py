"""``mkbench`` -- command line of the experiment base.

    python bench/mkbench.py list [--json]                          registries and experiments (with aliases)
    python bench/mkbench.py run <config.yaml | dir | alias> [--workers N] [--limit K] [--no-resume]
    python bench/mkbench.py analyse <dir | alias>                  results/analysis.json + tables/
    python bench/mkbench.py verify <dir | alias> [--rtol 1e-6]     re-run the analysis on stored raw, compare
    python bench/mkbench.py verify --all [--sample N --seed S] [--rtol 1e-12 --atol 1e-14]
                                                   the same for every experiment (or a random sample);
                                                   numbers and verdicts only, rendered tables skipped
    python bench/mkbench.py resample <dir | alias> [--cells K] [--seeds S] [--rtol 1e-6]
                                                   re-train a sample of stored jobs, compare
Experiment directories are searched under ``experiments/`` of the repository (or --root).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from typing import Dict, List, Optional

from . import _CHECKOUT_ROOT, registry, tables
from .analysis import analyse_dir, experiment_records, extra_tables, load_spec
from .common.jsonl import read_records
from .compare import DEFAULT_IGNORE, TIMING_KEYS, VERIFY_IGNORE, compare_json, compare_records, record_key
from .config import ConfigError, ExperimentConfig, load_config
from .execution import ExecutionInputs, execution_base, execution_hash, stored_execution_filter
from .plan import ExperimentPlan, resolve_records
from .runner import _run_plan, run

__all__ = ["main", "find_experiments", "resolve_experiment"]


def _exp_root(arg: Optional[str]) -> str:
    if arg:
        return arg
    return str(_CHECKOUT_ROOT / "experiments")


def find_experiments(root: str) -> Dict[str, Dict[str, object]]:
    """name -> {dir, aliases} for every experiments/<dir>/config.yaml."""
    out: Dict[str, Dict[str, object]] = {}
    if not os.path.isdir(root):
        return out
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "config.yaml")
        if os.path.isfile(p):
            try:
                cfg = load_config(p, validate=False)
                out[cfg.name] = {"dir": os.path.join(root, d), "aliases": cfg.aliases}
            except Exception as e:  # listed, not fatal
                out[d] = {"dir": os.path.join(root, d), "aliases": [], "error": str(e)}
    return out


def resolve_experiment(arg: str, root: str) -> str:
    """Config file, experiment directory, experiment name or alias -> experiment directory."""
    if os.path.isfile(arg):
        return os.path.dirname(os.path.abspath(arg))
    if os.path.isdir(arg) and os.path.isfile(os.path.join(arg, "config.yaml")):
        return os.path.abspath(arg)
    for name, info in find_experiments(root).items():
        if arg == name or arg in info["aliases"]:
            return str(info["dir"])
    raise SystemExit(f"mkbench: no experiment {arg!r} (file, directory, name or alias) under {root}")


def _load_experiment(arg: str, root: str) -> ExperimentConfig:
    return load_config(arg if os.path.isfile(arg) else resolve_experiment(arg, root))


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def cmd_list(a) -> int:
    reg = registry.describe()
    exps = find_experiments(_exp_root(a.root))
    if a.json:
        print(json.dumps({"registry": reg, "experiments": exps}, indent=1, default=str))
        return 0
    for kind, items in reg.items():
        print(f"{kind}s:")
        for it in items:
            al = f" (aliases: {', '.join(it['aliases'])})" if it["aliases"] else ""
            print(f"  {it['name']:<16} {it['doc']}{al}")
    print("experiments:" + ("" if exps else " (none yet)"))
    for name, info in exps.items():
        al = f" (aliases: {', '.join(info['aliases'])})" if info["aliases"] else ""
        print(f"  {name:<24} {os.path.relpath(str(info['dir']))}{al}")
    return 0


def cmd_run(a) -> int:
    cfg = _load_experiment(a.experiment, _exp_root(a.root))
    s = run(cfg, workers=a.workers, limit=a.limit, resume=not a.no_resume)
    return 1 if s["errors"] else 0


def _analyse_to(cfg: ExperimentConfig | str | os.PathLike[str], out_dir: str,
                raw: Optional[str] = None) -> Dict[str, object]:
    if not isinstance(cfg, ExperimentConfig):
        cfg = load_config(cfg)
    d = cfg.root or os.getcwd()
    res = analyse_dir(d, raw_path=raw, cfg=cfg)
    _write(os.path.join(out_dir, "analysis.json"), json.dumps(res, indent=1, default=float) + "\n")
    sp = os.path.join(d, "analysis.yaml")
    extra = extra_tables(res, load_spec(sp) if os.path.isfile(sp) else {})
    for name, text in extra.items():
        _write(os.path.join(out_dir, "tables", name), text)
    if extra:
        return res
    _write(os.path.join(out_dir, "tables", "cells.md"), tables.markdown_cells(res))
    if res.get("comparisons"):
        _write(os.path.join(out_dir, "tables", "comparisons.md"), tables.markdown_comparisons(res))
        _write(os.path.join(out_dir, "tables", "comparisons.tex"), tables.latex_comparisons(res))
    return res


def cmd_analyse(a) -> int:
    cfg = _load_experiment(a.experiment, _exp_root(a.root))
    res = _analyse_to(cfg, cfg.output_dir)
    for line in res.get("summary", []) or []:
        print(line)
    for rv, c in (res.get("comparisons") or {}).items():
        print(f"{res['ours']} vs {rv}: {c['verdict']} (cells {c['sign']['n']}, p {c['sign']['p']:.3g})")
    print(f"-> {os.path.join(cfg.output_dir, 'analysis.json')}")
    return 0


# Rendered-table keys of analysis.json: their text carries rounding-level numbers formatted to the last digit,
# which differ between BLAS / libm builds.  ``verify --all`` (CI) compares numbers and verdicts only;
# byte-identical tables are a reference-platform check (tests marked ``reference_platform``).
TABLE_KEYS = (r"^tables$", r"^table_run$")


def _verify_one(cfg: ExperimentConfig, rtol: float, atol: float, skip_tables: bool, verbose: bool = True,
                timing_ratio: Optional[float] = 3.0):
    """Re-run the analysis of one experiment on its stored raw; return (name, status, n_diffs).

    Timing results (keys ``TIMING_KEYS``) are recomputed from the stored raw, so they are compared too,
    within a factor ``timing_ratio`` (None: ignored, as before).  Provenance is never compared."""
    stored_p = os.path.join(cfg.output_dir, "analysis.json")
    if not os.path.isfile(stored_p):
        if verbose:
            print(f"verify: no stored {stored_p}; run `python bench/mkbench.py analyse` first")
        return cfg.name, "no stored analysis", -1
    with open(stored_p, encoding="utf-8") as fh:
        stored = json.load(fh)
    with tempfile.TemporaryDirectory() as tmp:
        fresh = _analyse_to(cfg, tmp)
    fresh = json.loads(json.dumps(fresh, default=float))       # JSON round trip: tuples -> lists
    tables_ = TABLE_KEYS if skip_tables else ()
    if timing_ratio is None:
        diffs = compare_json(stored, fresh, rtol=rtol, atol=atol, ignore=DEFAULT_IGNORE + tables_)
    else:
        diffs = compare_json(stored, fresh, rtol=rtol, atol=atol, ignore=VERIFY_IGNORE + tables_,
                             timing=TIMING_KEYS, timing_ratio=timing_ratio)
    if verbose:
        for x in diffs[:30]:
            print("  DIFF", x)
    return cfg.name, ("identical" if not diffs else "differs"), len(diffs)


def cmd_verify(a) -> int:
    if a.all:
        return _verify_all(a)
    if not a.experiment:
        print("python bench/mkbench.py verify: give an experiment or --all", file=sys.stderr)
        return 2
    cfg = _load_experiment(a.experiment, _exp_root(a.root))
    name, status, n = _verify_one(cfg, a.rtol, a.atol if a.atol is not None else 1e-300, a.skip_tables,
                                  timing_ratio=_timing_ratio(a))
    if n < 0:
        return 2
    print(f"verify {name}: {'identical within rtol=%g' % a.rtol if not n else f'{n} differences'}")
    return 1 if n else 0


def _timing_ratio(a) -> Optional[float]:
    return None if a.no_check_timing else float(a.timing_ratio)


def _verify_all(a) -> int:
    root = _exp_root(a.root)
    if not os.path.isdir(root):
        print(f"python bench/mkbench.py verify --all: no experiments directory {root}", file=sys.stderr)
        return 2
    exps = find_experiments(root)
    if not exps:
        print(f"python bench/mkbench.py verify --all: no experiments (*/config.yaml) under {root}", file=sys.stderr)
        return 2
    broken = sorted(n for n, info in exps.items() if "error" in info)
    names = sorted(n for n, info in exps.items() if "error" not in info and n not in set(a.exclude or ()))
    if a.sample is not None and a.sample < len(names):
        names = sorted(random.Random(a.seed).sample(names, a.sample))
    rtol = a.rtol if a.rtol_given else 1e-12
    atol = a.atol if a.atol is not None else 1e-14
    rows, bad = [], 0
    for n in names:
        try:
            cfg = load_config(str(exps[n]["dir"]))
            name, status, k = _verify_one(cfg, rtol, atol, skip_tables=True, verbose=a.verbose,
                                          timing_ratio=_timing_ratio(a))
        except Exception as e:  # an analysis that cannot run is a failure, reported per experiment
            name, status, k = n, f"error: {type(e).__name__}: {e}", -1
        rows.append((name, status, k))
        bad += status != "identical"
        print(f"  {name:<34} {status}{'' if k <= 0 else f' ({k} differences)'}", flush=True)
    for n in broken:   # an unreadable config is a failure, never silently dropped
        print(f"  ERROR {n}: {exps[n]['error']}", flush=True)
        rows.append((n, "error", -1))
        bad += 1
    for n in sorted(set(a.exclude or ()) & set(exps)):
        print(f"  {n:<34} excluded")
    print(f"verify --all: {len(rows) - bad}/{len(rows)} identical (rtol={rtol:g}, atol={atol:g}, tables skipped)")
    return 1 if bad or not rows else 0


def _check_resample_completeness(name: str, expected: set[tuple], fresh: list[dict], report: dict) -> None:
    if not expected:
        print(f"resample {name}: no records selected for comparison", file=sys.stderr)
        report["ok"] = False
        return
    missing = expected - {record_key(r) for r in fresh}
    if missing:
        print(f"resample {name}: no result for {len(missing)} selected record(s):", file=sys.stderr)
        for key in sorted(missing, key=repr):
            print(f"  {key!r}", file=sys.stderr)
        report["ok"] = False


def _resample_execution_matches(plan, inputs, cell, row, input_value=None) -> bool:
    saved = row.get("execution_hash")
    if not saved:
        return True  # Historical records have no fingerprint to compare against.
    base = execution_base(plan.cfg, plan.task, cell, inputs)
    if saved == execution_hash(base, input_value):
        return True
    print(f"resample {plan.cfg.name}: {cell.key}: current execution inputs do not match the stored record",
          file=sys.stderr)
    return False


def _resample_sequential(a, plan, stored) -> int:
    """Sequential tasks: re-run a sample of stored (cell, seed, step) records, compare field by field."""
    from .runner import run_sweep
    cfg, task = plan.cfg, plan.task
    rng = random.Random(a.sample_seed)
    cells = sorted({r["cell"] for r in stored})
    pick = set(rng.sample(cells, min(a.cells, len(cells))))
    by_cell: Dict[str, List[Dict[str, object]]] = {}
    for r in stored:
        if r["cell"] in pick and (a.max_step is None or int(r["step"]) <= a.max_step):
            by_cell.setdefault(r["cell"], []).append(r)
    chosen = []
    for c in sorted(by_cell):
        rs = sorted(by_cell[c], key=lambda r: r["step"])
        chosen += rng.sample(rs, min(a.steps, len(rs)))
    cfg_dict, root = cfg.to_dict(), cfg.root
    inputs = ExecutionInputs()
    by_key = {record_key(r): r for r in stored}
    fresh = []
    for r in chosen:
        cell = plan.matching_cell(record_key(r)[:2], r.get("job_hash"), resample=True)
        if cell is None:
            continue
        if blocker := task.execution_blocker(cell):
            print(f"resample {cfg.name}: {blocker}", file=sys.stderr)
            continue
        value = None
        if (key := task.prerequisite(cell)) is not None:
            planned = plan.matching_cell(key[:2]) is not None
            prerequisite = by_key.get(key) if planned else None
            if planned and prerequisite is None:
                print(f"resample {cfg.name}: {cell.key}: no successful prerequisite {key[0]}", file=sys.stderr)
                continue
            try:
                value = task.input_value(cell, prerequisite)
            except ValueError as exc:
                print(f"resample {cfg.name}: {cell.key}: {exc}", file=sys.stderr)
                continue
        if not _resample_execution_matches(plan, inputs, cell, r, value):
            continue
        new = run_sweep(cfg_dict, root, cell, r["seed"], [], only_steps=[r["step"]], input_value=value)
        fresh += new
        if a.verbose and new:
            print("  ran", r["cell"], r["step"], new[-1].get("timing"), flush=True)
    from .compare import DEFAULT_IGNORE
    comparable = [task.comparable_resample(by_key[record_key(r)], r) for r in fresh]
    rep = compare_records(stored, comparable, rtol=a.rtol, fields=("node", "metrics"), atol=a.atol,
                          ignore=DEFAULT_IGNORE + tuple(task.resample_ignore))
    sample = [record_key(r) for r in chosen]
    _check_resample_completeness(cfg.name, set(sample), fresh, rep)
    idx = {record_key(r): r for r in stored}
    summ = task.resample_summary([(idx[record_key(r)], r) for r in fresh if record_key(r) in idx])
    for x in rep["diffs"][:30]:
        print("  DIFF", {k: x[k] for k in ("cell", "step", "path", "a", "b", "rel") if k in x})
    for k, v in summ.items():
        print(f"  {k}: {v}")
    print(f"resample {cfg.name}: {rep['compared']} steps compared, max rel diff {rep['max_rel']:.3g}, "
          f"{len(rep['diffs'])} beyond rtol={a.rtol:g} (atol={a.atol:g}), {len(rep['unmatched'])} unmatched")
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"compare": rep, "summary": summ, "sample": sample,
                       "fresh": fresh}, fh, indent=1, default=str)
    return 0 if rep["ok"] else 1


def cmd_resample(a) -> int:
    cfg = _load_experiment(a.experiment, _exp_root(a.root))
    plan = ExperimentPlan(cfg)
    if plan.sequential:
        stored = [r for r in experiment_records(cfg, plan=plan) if r.get("status") == "ok"]
        if not stored:
            print(f"resample: no stored records for {cfg.name}")
            return 2
        return _resample_sequential(a, plan, stored)
    stored = [r for r in read_records(cfg.raw_path) if r.get("status") == "ok"]
    if not stored:
        print(f"resample: no stored records in {cfg.raw_path}")
        return 2
    resolved, _ = resolve_records(plan, stored, accept=stored_execution_filter(plan, cfg.raw_path, stored))
    rng = random.Random(a.sample_seed)
    by_cell: Dict[str, set[int]] = {}
    for r in stored:
        by_cell.setdefault(r["cell"], set()).add(int(r["seed"]))
    cells = sorted(by_cell)
    pick_cells = set(rng.sample(cells, min(a.cells, len(cells))))
    chosen = {(c, s) for c, seeds in by_cell.items() if c in pick_cells
              for s in rng.sample(sorted(seeds), min(a.seeds, len(seeds)))}
    # Report stale-only keys as missing instead of silently resampling a different pair.
    inputs = ExecutionInputs()
    eligible = {key for key in chosen if key in resolved and (cell := plan.matching_cell(key)) is not None
                and _resample_execution_matches(plan, inputs, cell, resolved[key])}
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "runs.jsonl")
        _run_plan(plan, workers=a.workers, resume=False, out_path=out, provenance=False,
                  select=lambda c, s: (c.key, s) in eligible, log=lambda m: None, persist_selection=False)
        fresh = read_records(out)
    rep = compare_records(list(resolved.values()), fresh, rtol=a.rtol)
    _check_resample_completeness(cfg.name, chosen, fresh, rep)
    for x in rep["diffs"][:30]:
        print("  DIFF", x)
    print(f"resample {cfg.name}: {rep['compared']} jobs compared, max rel diff {rep['max_rel']:.3g}, "
          f"{len(rep['diffs'])} beyond rtol={a.rtol:g}, {len(rep['unmatched'])} unmatched")
    return 0 if rep["ok"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python bench/mkbench.py", description="minimal-kan experiment base")
    p.add_argument("--root", help="experiments directory (default: <repo>/experiments)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list", help="registries and experiments")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_list)
    s = sub.add_parser("run", help="run pending jobs of an experiment")
    s.add_argument("experiment")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--limit", type=int)
    s.add_argument("--no-resume", action="store_true")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("analyse", help="analysis.json and tables from raw records")
    s.add_argument("experiment")
    s.add_argument("--rtol", type=float, default=1e-6)
    s.set_defaults(fn=cmd_analyse)
    s = sub.add_parser("verify", help="re-run the analysis and compare with results/")
    s.add_argument("experiment", nargs="?")
    s.add_argument("--all", action="store_true", help="every experiment under the experiments directory")
    s.add_argument("--sample", type=int, default=None, help="--all: a random sample of N experiments")
    s.add_argument("--seed", type=int, default=0, help="--all: seed of the sample")
    s.add_argument("--exclude", nargs="*", default=[], help="--all: experiment names to skip")
    s.add_argument("--rtol", type=float, default=None,
                   help="relative tolerance (default 1e-6 for one experiment, 1e-12 for --all)")
    s.add_argument("--atol", type=float, default=None,
                   help="absolute floor (default none for one experiment, 1e-14 for --all)")
    s.add_argument("--skip-tables", action="store_true", help="do not compare rendered tables")
    s.add_argument("--timing-ratio", type=float, default=3.0,
                   help="timing results (seconds, s_per_epoch, ...) agree within this factor (default 3)")
    s.add_argument("--no-check-timing", action="store_true", help="ignore timing results (former behaviour)")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(fn=cmd_verify)
    s = sub.add_parser("resample", help="re-train a sample of stored jobs and compare with raw")
    s.add_argument("experiment")
    s.add_argument("--cells", type=int, default=4)
    s.add_argument("--seeds", type=int, default=1)
    s.add_argument("--sample-seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--rtol", type=float, default=1e-6)
    s.add_argument("--atol", type=float, default=1e-300,
                   help="absolute floor below which numeric differences are not counted")
    s.add_argument("--steps", type=int, default=1, help="sequential tasks: steps per sampled cell")
    s.add_argument("--max-step", type=int, default=None, help="sequential tasks: largest step sampled")
    s.add_argument("--json-out", default=None, help="write the comparison report to this file")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(fn=cmd_resample)
    a = p.parse_args(argv)
    if a.cmd == "verify":
        a.rtol_given = a.rtol is not None
        if a.rtol is None:
            a.rtol = 1e-6
    try:
        return int(a.fn(a) or 0)
    except ConfigError as e:
        print(f"mkbench: config error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
