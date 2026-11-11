#!/usr/bin/env python3
"""Phase 5, step S1: copy the stored raw data read by the experiments out of the former directories
experiments/paper-ml/<ID>/raw/ and experiments/kan2/raw/ into experiments/<name>/results/raw/ and rewrite
the paths in config.yaml (relative to the experiment directory) and analysis.yaml (relative to the
repository root).

  python tools/migrate_raw_paths.py --dry-run   # print the plan
  python tools/migrate_raw_paths.py             # copy, check sha256, rewrite configs

A file read by several experiments has one owner (SHARED); the others refer to it through
../<owner>/results/raw/...  Copies only (the former directories are removed in a later step); every copy
is checked against its source by sha256.  Also copied: the .npz edge arrays next to EC3/EC3x records, the
EC1 files read through ec1_raw (EC2), the provenance records of the former paper-ml raw directories, and
the T-ML-11 patches (-> experiments/forecasting-calendar-edges/patches/).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP = os.path.join(ROOT, "experiments")
OLD = ("paper-ml", "kan2")
TOK = re.compile(r"""(?<![\w/.-])((?:\.\./|experiments/)(?:paper-ml|kan2)/[^\s"'\],]*)""")
SHARED = {  # former file (relative to experiments/) -> owner experiment
    "paper-ml/T-ML-12/raw/L/full.jsonl": "param-efficiency",
    "kan2/raw/EC1-all.json": "coefficients-to-tolerance",
    "kan2/raw/EX2-timing.json": "kan2-step-time",
}
SHARED_GLOB = {  # owners of whole groups
    r"kan2/raw/EC2t-[^/]*\.json": "kan2-step-time",
    r"kan2/raw/EC2-[^/]*_[^/]*\.json": "edge-training-stability",
    r"kan2/raw/EX2-EX2_train_[^/]*\.json": "rbf-width-and-damped-harmonic",
}
EC1_TAGS = ("f2e2", "ET15", "EP27")  # kan2_compare_e._train.CFG1: EC1-<tag>[-hat].json read through ec1_raw
PATCHES_FROM = "paper-ml/T-ML-11/patches"
PATCHES_TO = "forecasting-calendar-edges/patches"


def tracked() -> set:
    out = subprocess.run(["git", "ls-files", "experiments"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split()
    return {p[len("experiments/"):] for p in out}


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def split_old(rel: str):
    """'paper-ml/E15/raw/x.json' -> ('paper-ml/E15/raw', 'x.json'); 'kan2/raw' -> ('kan2/raw', '')."""
    m = re.match(r"(paper-ml/[^/]+/raw|kan2/raw)(?:/(.*))?$", rel)
    if not m:
        raise SystemExit(f"not under a former raw directory: {rel}")
    return m.group(1), m.group(2) or ""


def owner_of(f: str, referrers: set) -> str:
    if f in SHARED:
        return SHARED[f]
    for pat, o in SHARED_GLOB.items():
        if re.fullmatch(pat, f):
            return o
    if len(referrers) != 1:
        raise SystemExit(f"{f}: read by {sorted(referrers)} and has no owner in SHARED")
    return next(iter(referrers))


def scan():
    """[(exp, file, line_no, token, base)] for every path token outside comments."""
    refs = []
    for exp in sorted(os.listdir(EXP)):
        d = os.path.join(EXP, exp)
        if exp in OLD or not os.path.isfile(os.path.join(d, "config.yaml")):
            continue
        for fn, base in (("config.yaml", "exp"), ("analysis.yaml", "repo")):
            p = os.path.join(d, fn)
            if not os.path.isfile(p):
                continue
            for i, line in enumerate(open(p, encoding="utf-8").read().split("\n")):
                code = re.split(r"(?:^|\s)#", line, maxsplit=1)[0]
                for m in TOK.finditer(code):
                    refs.append((exp, fn, i, m.group(1), base))
    return refs


def files_of(tok: str, exp: str, trk: set):
    rel = tok[3:] if tok.startswith("../") else tok[len("experiments/"):]
    root, rest = split_old(rel)
    if rest == "":  # a whole directory: ec1_raw of EC2
        names = [f"EC1-{t}{h}.json" for t in EC1_TAGS for h in ("", "-hat")]
        fs = [f"{root}/{n}" for n in names if f"{root}/{n}" in trk]
        return rel, root, rest, fs
    full = os.path.join(EXP, rel)
    if os.path.isdir(full):  # e.g. ec3-val
        fs = sorted(f for f in trk if f.startswith(rel.rstrip("/") + "/"))
    else:
        fs = sorted(os.path.relpath(f, EXP) for f in glob.glob(full))
    if not fs:
        raise SystemExit(f"{exp}: {tok} matches nothing")
    bad = [f for f in fs if f not in trk]
    if bad:
        raise SystemExit(f"{exp}: {tok} matches untracked files {bad[:3]}")
    return rel, root, rest, fs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    trk = tracked()
    refs = scan()
    referrers = {}  # file -> set(exp)
    plan = []
    for exp, fn, i, tok, base in refs:
        rel, root, rest, fs = files_of(tok, exp, trk)
        for f in fs:
            referrers.setdefault(f, set()).add(exp)
        plan.append((exp, fn, i, tok, base, rel, root, rest, fs))
    copies = {}  # former file -> destination (relative to experiments/)
    rewrites = []
    for exp, fn, i, tok, base, rel, root, rest, fs in plan:
        owners = {owner_of(f, referrers[f]) for f in fs}
        if len(owners) != 1:
            raise SystemExit(f"{exp}: {tok} spans owners {owners}")
        own = owners.pop()
        for f in fs:
            copies[f] = f"{own}/results/raw/{split_old(f)[1]}"
            if re.search(r"/EC3x?-[^/]*\.json$", f):
                npz = f[:-5] + ".npz"
                if npz in trk:
                    copies[npz] = f"{own}/results/raw/{split_old(npz)[1]}"
        tail = ("/" + rest) if rest else ""
        if base == "exp":
            new = f"results/raw{tail}" if own == exp else f"../{own}/results/raw{tail}"
        else:
            new = f"experiments/{own}/results/raw{tail}"
        rewrites.append((exp, fn, i, tok, new))
    # provenance records of the former paper-ml raw directories go with their data
    by_root = {}
    for f, dst in copies.items():
        r = split_old(f)[0]
        if r.startswith("paper-ml/"):
            by_root.setdefault(r, set()).add(dst.split("/results/raw/")[0])
    for r, owns in by_root.items():
        if len(owns) != 1:
            continue
        own = owns.pop()
        for f in sorted(trk):
            if f.startswith(r + "/") and os.path.basename(f).startswith("PROVENANCE") and f not in copies:
                copies[f] = f"{own}/results/raw/{split_old(f)[1]}"
    for f in sorted(trk):
        if f.startswith(PATCHES_FROM + "/"):
            copies[f] = PATCHES_TO + f[len(PATCHES_FROM):]
    nbytes = sum(os.path.getsize(os.path.join(EXP, f)) for f in copies)
    print(f"files to copy: {len(copies)}, {nbytes / 2**20:.1f} MiB; path rewrites: {len(rewrites)}")
    table = {}
    for f, dst in copies.items():
        k = (split_old(f)[0] if not f.startswith(PATCHES_FROM) else PATCHES_FROM, dst.split("/")[0])
        table[k] = table.get(k, 0) + 1
    for (src, own), n in sorted(table.items(), key=lambda kv: kv[0][1]):
        print(f"  {own:34s} <- {src:28s} {n:4d} files")
    if a.dry_run:
        for r in rewrites:
            print("  rewrite", r)
        return 0
    rep = []
    for f, dst in sorted(copies.items()):
        s, t = os.path.join(EXP, f), os.path.join(EXP, dst)
        os.makedirs(os.path.dirname(t), exist_ok=True)
        if os.path.exists(t):
            if sha(t) != sha(s):
                raise SystemExit(f"{dst} exists with other content")
        else:
            shutil.copy2(s, t)
        h1, h2 = sha(s), sha(t)
        if h1 != h2:
            raise SystemExit(f"sha256 mismatch {f} -> {dst}")
        rep.append({"from": "experiments/" + f, "to": "experiments/" + dst, "sha256": h1})
    edits = {}
    for exp, fn, i, tok, new in rewrites:
        edits.setdefault((exp, fn), []).append((i, tok, new))
    for (exp, fn), es in edits.items():
        p = os.path.join(EXP, exp, fn)
        lines = open(p, encoding="utf-8").read().split("\n")
        for i, tok, new in es:
            m = re.search(r"(?:^|\s)#", lines[i])
            head, tail = (lines[i][:m.start()], lines[i][m.start():]) if m else (lines[i], "")
            if head.count(tok) < 1:
                raise SystemExit(f"{exp}/{fn}:{i + 1}: token {tok} not found")
            lines[i] = head.replace(tok, new, 1) + tail
        open(p, "w", encoding="utf-8").write("\n".join(lines))
    out = os.path.join(EXP, "RAW-MOVED-S1.json")
    json.dump({"note": "phase 5 S1: former raw copied into experiments/<name>/results/raw (sha256 equal)",
               "files": rep}, open(out, "w", encoding="utf-8"), indent=1)
    print(f"copied and verified: {len(rep)} files (sha256 equal); record: experiments/RAW-MOVED-S1.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
