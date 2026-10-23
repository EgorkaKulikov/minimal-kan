"""Run one experiment script and write PROVENANCE next to its raw output.

usage: run_prov.py NAME SCRIPT STDOUT_FILE OUT1 [OUT2 ...] [--load-every SEC]

Writes experiments/raw/PROVENANCE-rerun2-NAME.json: commit, dirty flag of
the code (git status --porcelain outside experiments/raw, experiments/tables,
experiments/figures, experiments/rerun2/logs), the command, interpreter and
library versions, BLAS thread variables, load average (start, end and, with
--load-every, samples during the run), wall time, return code and sha256 of
the outputs.  The load is recorded, never used as a gate.
"""
import hashlib, json, os, platform, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCRIPTS = os.path.join(ROOT, "experiments", "scripts")
RAW = os.path.join(ROOT, "experiments", "raw")
NOT_CODE = ("experiments/raw/", "experiments/tables/", "experiments/figures/",
            "experiments/rerun2/logs/")


def git(*a, strip=True):
    out = subprocess.run(["git", "-C", ROOT, *a], capture_output=True,
                         text=True).stdout
    return out.strip() if strip else out


def status():
    # porcelain lines are "XY path": no strip, the leading blank is part of XY
    lines = [l for l in git("status", "--porcelain", strip=False).splitlines() if l]
    code = [l for l in lines if not l[3:].startswith(NOT_CODE)]
    return lines, code


def sha(p):
    if not os.path.exists(p):
        return None
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def versions():
    v = {"python": sys.version.split()[0], "platform": platform.platform(),
         "machine": platform.machine()}
    for m in ("torch", "numpy", "scipy", "mpmath"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    try:
        import torch
        v["torch_num_threads"] = torch.get_num_threads()
    except Exception:
        pass
    return v


def main():
    argv = sys.argv[1:]
    every = None
    if "--load-every" in argv:
        i = argv.index("--load-every")
        every = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    name, script, stdout_file, outs = argv[0], argv[1], argv[2], argv[3:]
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    all0, code0 = status()
    prov = {"name": name, "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(code0), "dirty_code_files": code0,
            "porcelain_at_start": all0,
            "command": f"cd experiments/scripts && {sys.executable} -u {script}",
            "env": {k: os.environ.get(k) for k in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "GRANT_Y1_ONLY")},
            "versions": versions(), "cpu_count": os.cpu_count(),
            "loadavg_start": os.getloadavg(),
            "start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if code0:
        print(f"REFUSE {name}: code tree dirty: {code0}", file=sys.stderr)
        prov["rc"] = "refused-dirty"
    else:
        samples, stop = [], threading.Event()

        def sampler():
            while not stop.wait(every):
                samples.append((round(time.time(), 1), os.getloadavg()))
        if every:
            threading.Thread(target=sampler, daemon=True).start()
        t0 = time.time()
        with open(stdout_file, "w") as fo, \
                open(os.path.join(HERE, "logs", name + ".err"), "w") as fe:
            rc = subprocess.run([sys.executable, "-u", script], cwd=SCRIPTS,
                                stdout=fo, stderr=fe).returncode
        stop.set()
        prov.update(rc=rc, wall_s=round(time.time() - t0, 1),
                    loadavg_end=os.getloadavg(),
                    end=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        if every:
            prov["load_samples"] = samples
        prov["dirty_code_at_end"] = status()[1]
    prov["outputs"] = {os.path.relpath(p, ROOT): sha(p) for p in
                       (os.path.join(RAW, o) for o in outs)}
    with open(os.path.join(RAW, f"PROVENANCE-rerun2-{name}.json"), "w") as f:
        json.dump(prov, f, indent=1)
    print(f"{name} rc={prov['rc']}")
    sys.exit(0 if prov["rc"] == 0 else 1)


if __name__ == "__main__":
    main()
