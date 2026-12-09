"""Run the frozen PR #9 algorithm on prospective transfer jobs, plus original replay.
Only exact, checked source substitutions are permitted in isolated copies.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.stats import binomtest
from transfer_targets import TARGETS, SEEDS, jobs

PIN = "c6a38f91d4ae9b5fad591af295dabd96abc4c181"
BLOBS = {
    "run.py": "9033357bc7a58b3417d2175f5606e1c391b22ab6",
    "coverage.py": "b27aecdba3c66da8916962d5675dc08d8b740c63",
    "tail_regularizer.py": "9bc3779bbc685f857d013515463bac7b4ce44602",
    "audit_base.py": "a55277350fb3d68c921e643f4de31922b0a85dce",
    "audit_coverage.py": "a640396e7e1b911cb2010cd1b7acf42a3f0dd017",
}
PRIMARY = ("alternating_common_output", "alternating_fixed_hidden", "alternating_all", "frozen_output_budget")
HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\x00"+data).hexdigest()


def tree_hash(folder):
    entries = []
    for item in folder.iterdir():
        if item.name == "__pycache__":
            continue
        if item.is_symlink():
            raise RuntimeError("Unexpected symlink in src")
        if item.is_dir():
            entries.append((item.name+"/", b"40000 ", tree_hash(item)))
        else:
            entries.append((item.name, b"100755 " if item.stat().st_mode & 0o111 else b"100644 ", blob(item.read_bytes())))
    data = b"".join(mode+name.rstrip("/").encode()+b"\x00"+bytes.fromhex(digest) for name, mode, digest in sorted(entries))
    return hashlib.sha1(b"tree "+str(len(data)).encode()+b"\x00"+data).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def read(path):
    return json.loads(path.read_text())


def replace(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Unexpected frozen source: "+old)
    return source.replace(old, new, 1)


def prepare(repo, stage, series):
    src = repo/"experiments/adaptive-multilayer/nonlinear"
    # No changes to the installed library or the checked-out frozen sources.
    # Also accept the uploaded ZIP snapshot: verify the actual source tree
    # using Git object hashes, independent of the presence of .git.
    if tree_hash(repo/"src") != "23c95f5e079950f069ae0a012673bea555922b69":
        raise RuntimeError("Frozen library tree mismatch")
    for line in (src/"protocol.sha256").read_text().splitlines():
        digest, name = line.split()
        if sha((src/name).read_bytes()) != digest:
            raise RuntimeError("Frozen protocol hash mismatch: "+name)
    stage.mkdir()
    for name, expected in BLOBS.items():
        data = (src/name).read_bytes()
        if blob(data) != expected:
            raise RuntimeError("Frozen blob mismatch: "+name)
        text = data.decode()
        if series != "replay":
            if name == "run.py":
                text = replace(text, "SEEDS=list(range(440001,440011))+list(range(441001,441011))", "SEEDS="+repr(SEEDS))
                text = replace(text, "def rmse(y,p):", "from transfer_targets import TARGETS, target\n\ndef rmse(y,p):")
                text = replace(text, "choices=['matched','detuned']", "choices=list(TARGETS)")
                text = replace(text, "{'matched':[2,1,4,3],'detuned':[2.3,1.2,3.4,2.7]}[a.regime]", "TARGETS[a.regime]")
            elif name in ("audit_base.py", "audit_coverage.py"):
                text = replace(text, "len(planned)==20", "len(planned)>0")
                text = replace(text, "==60", "==3*len(planned)")
                text = replace(text, "for regime in ('matched','detuned'):", "for regime in dict.fromkeys(r for r,_ in planned):")
                if name == "audit_base.py":
                    text = replace(text, "complete=len(results)==20", "complete=len(results)==len(planned)")
        compile(text, name, "exec")
        (stage/name).write_text(text)
    shutil.copyfile(HERE/"transfer_targets.py", stage/"transfer_targets.py")
    return {p.name: sha(p.read_bytes()) for p in sorted(stage.glob("*.py"))}


def launch(cmd, log, env):
    with log.open("w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return result.returncode


def stats(values):
    a = np.asarray(values)
    return dict(median=float(np.median(a)), q1=float(np.quantile(a,.25)), q3=float(np.quantile(a,.75)), max=float(np.max(a)))


def paired(a, b):
    a,b = np.asarray(a),np.asarray(b)
    delta = a-b
    wins,losses = int(np.sum(delta < -1e-13)),int(np.sum(delta > 1e-13))
    return dict(wins=wins,ties=len(a)-wins-losses,losses=losses,
                median_relative_reduction=float(np.median(1-a/b)) if np.all(b>0) else None,
                sign_p=float(binomtest(wins,wins+losses,.5,alternative="greater").pvalue) if wins+losses else 1.)


def summarize(records, plan):
    result = {}
    contrasts = []
    for family in dict.fromkeys(r for r,_ in plan):
        seeds = [s for r,s in plan if r==family]
        by = {}
        summary = {}
        for mode in PRIMARY:
            rr = [r for r in records if r["regime"]==family and r["mode"]==mode and r["rule"]=="coverage" and r["kind"]=="jump"]
            rows = {r["seed"]:r for r in rr}
            assert len(rr)==len(rows) and set(rows)==set(seeds)
            by[mode] = {k:[rows[s][k] for s in seeds] for k in ("test","max_abs_error","grid_rmse","grid_max_abs")}
            summary[mode] = {k:stats(v) for k,v in by[mode].items()}
        comparisons = {}
        for control in (*PRIMARY[:2], "frozen_output_budget"):
            comparisons[control] = {k:paired(by["alternating_all"][k],by[control][k]) for k in by[control]}
            if control != "frozen_output_budget":
                contrasts.append(comparisons[control]["test"])
        result[family] = dict(seeds=seeds, statistics=summary, alternating_all_vs=comparisons)
    adjusted = 0.
    for i, item in enumerate(sorted(contrasts,key=lambda x:x["sign_p"])):
        adjusted = max(adjusted,min(1.,(len(contrasts)-i)*item["sign_p"]))
        item["holm_p"] = adjusted
    return result


def replay_check(src, records):
    fields = ("test","grid_rmse","grid_max_abs","max_abs_error","train","val")
    with (src/"reference/results.csv").open() as f:
        refs = {(r["mode"],r["rule"],r["kind"]):r for r in csv.DictReader(f) if int(r["seed"])==441010}
    assert len(records)==len(refs)==55
    differences = []
    maxima = {k:0. for k in fields}
    for row in records:
        key = (row["mode"],row["rule"],row["kind"])
        ref = refs[key]
        if row["weight"] != float(ref["weight"]):
            differences.append([key,"weight",row["weight"],float(ref["weight"])])
        for k in fields:
            value=float(ref[k]); maxima[k]=max(maxima[k],abs(value-row[k]))
            if not np.isclose(value,row[k],atol=1e-9,rtol=1e-5):
                differences.append([key,k,row[k],value])
    return dict(passed=not differences,maximum_abs_delta=maxima,differences=differences)


def costs(root, plan):
    rows=[]
    for family,seed in plan:
        d=root/f"run_{seed}"
        c=read(d/"candidates_before_test.json")
        independent=c["pairs"]
        common=[r for r in independent if r["pair"][0]==r["pair"][1]]+c["common_restarts"]
        for mode, start, stage2 in [
            ("alternating_all",independent,"adaptive_all"),
            ("frozen_output_budget",independent,"adaptive_all"),
            ("alternating_fixed_hidden",independent,"fixed_hidden_budget"),
            ("alternating_common_output",common,"adaptive_common_output")]:
            states=start+c[stage2]+c[mode]
            assert len(states)==66
            rows.append(dict(family=family,seed=seed,mode=mode,fit_count=len(states),
                **{k:sum(r[k] for r in states) for k in ("nfev","njev","calls","jcalls")},
                cap_terminations=sum(r["termination"]==0 for r in states),
                screen_ls=len(read(d/"screen_before_test.json")[mode]),
                total_split_seconds=read(d/"results.json")["seconds"]))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,default=HERE.parents[2])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--series",choices=("replay","pilot","confirm"),required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--pilot-dir",type=Path)
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args()
    assert a.workers>=1
    repo=a.repo.resolve(); root=a.out.resolve(); root.mkdir(parents=True,exist_ok=False)
    stage=root/"_frozen"
    hashes=prepare(repo,stage,a.series)
    identity={p.name:sha(p.read_bytes()) for p in (HERE/"transfer.py",HERE/"transfer_targets.py",HERE/"PROTOCOL.md")}
    manifest=dict(series=a.series,pin=PIN,identity=identity,source_hashes=hashes,python=sys.version,
        platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__)
    write(root/"manifest.json",manifest)
    src=repo/"experiments/adaptive-multilayer/nonlinear"
    if a.series=="replay":
        plan=[("detuned",441010)]
        shutil.copyfile(src/"jobs.txt",root/"jobs.txt")
    else:
        plan=jobs(a.series)
        (root/"jobs.txt").write_text("".join(f"{r} {s}\n" for r,s in plan))
    if a.prepare_only: return
    if a.series=="confirm":
        folder=a.pilot_dir
        if folder is None: raise RuntimeError("Confirmation requires successful audited pilot")
        prior=read(folder/"manifest.json"); done=read(folder/"complete.json")
        assert prior["series"]=="pilot" and prior["identity"]==identity and prior["pin"]==PIN and done["passed"]
        assert prior["source_hashes"]==hashes and done["splits"]==len(jobs("pilot"))
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    def one(job):
        family,seed=job
        code=launch([sys.executable,str(stage/"run.py"),"--repo",str(repo),"--regime",family,"--seed",str(seed),"--out",str(root/f"run_{seed}")],root/f"run_{seed}.log",env)
        return dict(family=family,seed=seed,returncode=code)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        statuses=list(pool.map(one,plan))
    write(root/"job_status.json",statuses)
    if any(r["returncode"]!=0 for r in statuses): raise RuntimeError("Failed jobs retained; incomplete series")
    for script, name, partial in (("audit_base.py","base_audit.json","--allow-partial"),("audit_coverage.py","coverage_audit.json","--partial")):
        cmd=[sys.executable,str(stage/script),"--repo",str(repo),"--runs",str(root),"--out",str(root/name)]
        if a.series=="replay": cmd.append(partial)
        if launch(cmd,root/(script+".log"),env): raise RuntimeError("Audit failed: "+script)
    base=read(root/"base_audit.json"); cov=read(root/"coverage_audit.json")
    assert base["candidate_count"]==193*len(plan) and base["screen_count"]==250*len(plan)
    assert cov["score_candidates_checked"]==176*len(plan) and len(cov["records"])==55*len(plan)
    assert all(r["clip"]==0 for r in cov["records"])
    write(root/"costs.json",costs(root,plan))
    if a.series=="replay":
        check=replay_check(src,cov["records"])
        by={r["mode"]:r for r in read(root/"run_441010/results.json")["rows"]}
        with (src/"reference/results.csv").open() as f:
            for ref in csv.DictReader(f):
                if int(ref["seed"])==441010:
                    r=by[ref["mode"]]
                    if "/".join(r["hidden_spaces"])!=ref["hidden_spaces"] or "/".join(r["spaces"])!=ref["output_spaces"]:
                        check["differences"].append([ref["mode"],"spaces"])
        check["passed"]=not check["differences"]
        write(root/"replay_comparison.json",check)
        if not check["passed"]: raise RuntimeError("Replay differs from reference; inspect before continuing")
    else:
        assert base["complete"] and cov["complete"]
        write(root/"primary_summary.json",summarize(cov["records"],plan))
    write(root/"complete.json",dict(passed=True,series=a.series,splits=len(plan)))


if __name__=="__main__":
    main()
