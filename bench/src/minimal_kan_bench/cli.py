"""``mkbench`` -- command line of the experiment base.

    mkbench list [--json]                          registries and experiments (with aliases)
    mkbench run <config.yaml | dir | alias> [--workers N] [--limit K] [--no-resume]
    mkbench analyse <dir | alias>                  results/analysis.json + tables/
    mkbench verify <dir | alias> [--rtol 1e-6]     re-run the analysis on stored raw, compare
    mkbench resample <dir | alias> [--cells K] [--seeds S] [--rtol 1e-6]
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

from . import registry, tables
from .analysis import analyse_dir
from .compare import compare_json, compare_records
from .config import ConfigError, load_config
from .provenance import repo_root
from .runner import read_records, run

__all__ = ["main", "find_experiments", "resolve_experiment"]


def _exp_root(arg: Optional[str]) -> str:
    if arg:
        return arg
    root = repo_root() or os.getcwd()
    return os.path.join(root, "experiments")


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
    d = resolve_experiment(a.experiment, _exp_root(a.root))
    cfg = load_config(a.experiment if os.path.isfile(a.experiment) else d)
    s = run(cfg, workers=a.workers, limit=a.limit, resume=not a.no_resume)
    return 1 if s["errors"] else 0


def _analyse_to(d: str, out_dir: str, raw: Optional[str] = None) -> Dict[str, object]:
    res = analyse_dir(d, raw_path=raw)
    _write(os.path.join(out_dir, "analysis.json"), json.dumps(res, indent=1, default=float) + "\n")
    _write(os.path.join(out_dir, "tables", "cells.md"), tables.markdown_cells(res))
    if res.get("comparisons"):
        _write(os.path.join(out_dir, "tables", "comparisons.md"), tables.markdown_comparisons(res))
        _write(os.path.join(out_dir, "tables", "comparisons.tex"), tables.latex_comparisons(res))
    return res


def cmd_analyse(a) -> int:
    d = resolve_experiment(a.experiment, _exp_root(a.root))
    cfg = load_config(d)
    res = _analyse_to(d, cfg.output_dir)
    for rv, c in (res.get("comparisons") or {}).items():
        print(f"{res['ours']} vs {rv}: {c['verdict']} (cells {c['sign']['n']}, p {c['sign']['p']:.3g})")
    print(f"-> {os.path.join(cfg.output_dir, 'analysis.json')}")
    return 0


def cmd_verify(a) -> int:
    d = resolve_experiment(a.experiment, _exp_root(a.root))
    cfg = load_config(d)
    stored_p = os.path.join(cfg.output_dir, "analysis.json")
    if not os.path.isfile(stored_p):
        print(f"verify: no stored {stored_p}; run `mkbench analyse` first")
        return 2
    with open(stored_p, encoding="utf-8") as fh:
        stored = json.load(fh)
    with tempfile.TemporaryDirectory() as tmp:
        fresh = _analyse_to(d, tmp)
    fresh = json.loads(json.dumps(fresh, default=float))
    diffs = compare_json(stored, fresh, rtol=a.rtol)
    for x in diffs[:30]:
        print("  DIFF", x)
    print(f"verify {cfg.name}: {'identical within rtol=%g' % a.rtol if not diffs else f'{len(diffs)} differences'}")
    return 1 if diffs else 0


def cmd_resample(a) -> int:
    d = resolve_experiment(a.experiment, _exp_root(a.root))
    cfg = load_config(d)
    stored = [r for r in read_records(cfg.raw_path) if r.get("status") == "ok"]
    if not stored:
        print(f"resample: no stored records in {cfg.raw_path}")
        return 2
    rng = random.Random(a.sample_seed)
    cells = sorted({r["cell"] for r in stored})
    pick_cells = set(rng.sample(cells, min(a.cells, len(cells))))
    by_cell: Dict[str, List[int]] = {}
    for r in stored:
        if r["cell"] in pick_cells:
            by_cell.setdefault(r["cell"], []).append(int(r["seed"]))
    chosen = {(c, s) for c, ss in by_cell.items() for s in rng.sample(sorted(ss), min(a.seeds, len(ss)))}
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "runs.jsonl")
        run(cfg, workers=a.workers, resume=False, out_path=out, provenance=False,
            select=lambda c, s: (c.key, s) in chosen, log=lambda m: None)
        fresh = read_records(out)
    rep = compare_records(stored, fresh, rtol=a.rtol)
    for x in rep["diffs"][:30]:
        print("  DIFF", x)
    print(f"resample {cfg.name}: {rep['compared']} jobs compared, max rel diff {rep['max_rel']:.3g}, "
          f"{len(rep['diffs'])} beyond rtol={a.rtol:g}, {len(rep['unmatched'])} unmatched")
    return 0 if rep["ok"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="mkbench", description="minimal-kan experiment base")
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
    for name, fn, hlp in (("analyse", cmd_analyse, "analysis.json and tables from raw records"),
                          ("verify", cmd_verify, "re-run the analysis and compare with results/")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("experiment")
        s.add_argument("--rtol", type=float, default=1e-6)
        s.set_defaults(fn=fn)
    s = sub.add_parser("resample", help="re-train a sample of stored jobs and compare with raw")
    s.add_argument("experiment")
    s.add_argument("--cells", type=int, default=4)
    s.add_argument("--seeds", type=int, default=1)
    s.add_argument("--sample-seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--rtol", type=float, default=1e-6)
    s.set_defaults(fn=cmd_resample)
    a = p.parse_args(argv)
    try:
        return int(a.fn(a) or 0)
    except ConfigError as e:
        print(f"mkbench: config error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
