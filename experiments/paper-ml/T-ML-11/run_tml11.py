#!/usr/bin/env python3
"""T-ML-11 runner: one (dataset, horizon, method, seed, lradj, epochs) cell.

Every method (our arms A-D and the TSLib baselines) is run through the SAME
pinned TSLib `run.py` with the SAME seed patch, split, test windows
(drop_last=False) and metrics. Arms A-D share all optimisation settings
(Adam, lr 1e-4, batch 32, patience 3); baselines take their hyperparameters
from the official ETT scripts of the pinned commit (BASELINE_HP).

Output: one JSON line per run in raw/<tag>.jsonl (MSE/MAE from
results/<setting>/metrics.npy, number of test windows, P, wall time).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TSLIB = os.path.join(ROOT, "third_party", "Time-Series-Library")
SRC = os.path.join(ROOT, "src", "minimal_kan", "bench")  # dir of calendar_kan.py for the TSLib wrapper (MINIMAL_KAN_SRC)
TSLIB_COMMIT = "4e938a1767106324dd753b2a44832bf870a0252e"

DATA = {"ETTh1": ("ETTh1.csv", "h"), "ETTm1": ("ETTm1.csv", "t")}

# Official ETT scripts of the pinned commit (scripts/long_term_forecast/
# ETT_script) for DLinear and PatchTST. iTransformer has no ETTh1/ETTm1 script
# in TSLib at this commit; its own official scripts are used instead
# (thuml/iTransformer, scripts/multivariate_forecasting/ETT/iTransformer_ETTh1.sh
# and iTransformer_ETTm1.sh, branch main, checked 2026-10-21): e_layers 2;
# ETTh1 d_model = d_ff = 256 for H 96/192 and 512 for H 336/720; ETTm1 128.
BASELINE_HP = {
    "DLinear": lambda d, H: [],
    "iTransformer": lambda d, H: (lambda w: ["--d_model", w, "--d_ff", w])(
        {"ETTh1": "256" if H in (96, 192) else "512", "ETTm1": "128"}[d]),
    "PatchTST": lambda d, H: {
        ("ETTh1", 96): ["--e_layers", "1", "--n_heads", "2"],
        ("ETTh1", 192): ["--e_layers", "1", "--n_heads", "8"],
        ("ETTh1", 336): ["--e_layers", "1", "--n_heads", "8"],
        ("ETTh1", 720): ["--e_layers", "1", "--n_heads", "16"],
        ("ETTm1", 96): ["--e_layers", "1", "--n_heads", "2",
                        "--batch_size", "32"],
        ("ETTm1", 192): ["--e_layers", "3", "--n_heads", "2",
                         "--batch_size", "128"],
        ("ETTm1", 336): ["--e_layers", "1", "--n_heads", "4",
                         "--batch_size", "128"],
        ("ETTm1", 720): ["--e_layers", "3", "--n_heads", "4",
                         "--batch_size", "128"]}[(d, H)],
}
ARMS = ("A", "B", "C", "D")

# TimeKAN (Apache-2.0) at its own pinned commit; official per-cell scripts
# (scripts/ETTh1, scripts/ETTm1). Its run.py reads label_len 0 and lradj TST
# (OneCycleLR) by default. Patches: seed via --seed, test drop_last=False,
# PARAMS print (patches/timekan-seed-droplast.patch).
TIMEKAN = os.path.join(ROOT, "third_party", "TimeKAN")
TIMEKAN_COMMIT = "3a7c366a9e8547fd8840c5d27f25ee3e30615e33"
_TK = {  # (e_layers, ds_layers, lr, batch, begin_order, epochs, patience)
    ("ETTh1", 96): (2, 2, 0.01, 128, 0, 10, 10),
    ("ETTh1", 192): (2, 1, 0.01, 128, 0, 10, 10),
    ("ETTh1", 336): (2, 2, 0.01, 128, 0, 10, 10),
    ("ETTh1", 720): (2, 3, 0.01, 128, 1, 10, 10),
    ("ETTm1", 96): (2, 2, 0.005, 32, 1, 10, 10),
    ("ETTm1", 192): (2, 2, 0.01, 32, 1, 10, 10),
    ("ETTm1", 336): (3, 2, 0.01, 32, 1, 10, 10),
    ("ETTm1", 720): (2, 3, 0.01, 16, 1, 10, 10),
}


def timekan_cmd(a):
    path, freq = DATA[a.dataset]
    e, ds, lr, bs, bo, ep, pat = _TK[(a.dataset, a.horizon)]
    mid = f"{a.tag}_{a.dataset}_{a.horizon}_TimeKAN_s{a.seed}"
    cmd = [sys.executable, "-u", "run.py", "--task_name", "long_term_forecast",
           "--is_training", "1", "--root_path", "./dataset/ETT-small/",
           "--data_path", path, "--model_id", mid, "--model", "TimeKAN",
           "--data", a.dataset, "--features", "M", "--freq", freq,
           "--seq_len", "96", "--label_len", "0", "--pred_len", str(a.horizon),
           "--e_layers", str(e), "--enc_in", "7", "--c_out", "7",
           "--des", f"seed{a.seed}", "--itr", "1", "--d_model", "16",
           "--d_ff", "32", "--learning_rate", str(lr), "--batch_size", str(bs),
           "--train_epochs", str(ep), "--patience", str(pat),
           "--down_sampling_layers", str(ds), "--down_sampling_window", "2",
           "--begin_order", str(bo), "--num_workers", "0",
           "--seed", str(a.seed), "--checkpoints", a.ckpt]
    return cmd, mid


def build_cmd(a):
    path, freq = DATA[a.dataset]
    model = "CalendarKAN" if a.method in ARMS else a.method
    mid = f"{a.tag}_{a.dataset}_{a.horizon}_{a.method}_s{a.seed}_{a.lradj}{a.epochs}"
    cmd = [sys.executable, "-u", "run.py",
           "--task_name", "long_term_forecast", "--is_training", "1",
           "--root_path", "./dataset/ETT-small/", "--data_path", path,
           "--model_id", mid, "--model", model, "--data", a.dataset,
           "--features", "M", "--freq", freq, "--embed", "timeF",
           "--seq_len", "96", "--label_len", "48",
           "--pred_len", str(a.horizon), "--enc_in", "7", "--dec_in", "7",
           "--c_out", "7", "--factor", "3", "--d_layers", "1",
           "--des", f"seed{a.seed}", "--itr", "1",
           "--seed", str(a.seed), "--num_workers", "0", "--no_use_gpu",
           "--train_epochs", str(a.epochs), "--patience", "3",
           "--lradj", a.lradj, "--checkpoints", a.ckpt]
    if a.method in ARMS:
        cmd += ["--kan_arm", a.method, "--learning_rate", "0.0001",
                "--batch_size", "32"]
    else:
        hp = BASELINE_HP[a.method](a.dataset, a.horizon)
        if "--e_layers" not in hp:
            hp = ["--e_layers", "2"] + hp
        cmd += hp
    return cmd, mid


def parse_log(text):
    n_test = re.findall(r"^test (\d+)$", text, re.M)
    mse = re.findall(r"mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)", text)
    nparams = re.findall(r"^PARAMS (\d+)$", text, re.M)
    vali = re.findall(r"Vali Loss: ([0-9.eE+-]+|nan)", text)
    epochs = re.findall(r"^Epoch: (\d+) cost time", text, re.M)
    return dict(n_test=int(n_test[-1]) if n_test else None,
                mse=float(mse[-1][0]) if mse else None,
                mae=float(mse[-1][1]) if mse else None,
                params=int(nparams[-1]) if nparams else None,
                vali_last=vali[-1] if vali else None,
                vali_min=min((float(v) for v in vali if v != "nan"),
                             default=None),
                epochs_run=int(epochs[-1]) if epochs else 0,
                nan=("nan" in "".join(vali)) or (mse and "nan" in mse[-1][0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATA))
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lradj", default="type1")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--tag", default="pilot")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    raw = os.path.join(HERE, "raw")
    logs = os.path.join(raw, "logs")
    os.makedirs(logs, exist_ok=True)
    a.ckpt = os.path.join("/tmp", "tml11_ckpt") + "/"
    # Resume/dedup guard (2026-10-21): two drivers may share one tag. Skip a run
    # that already succeeded, and claim the run atomically before starting it.
    rkey = [a.dataset, a.horizon, a.method, a.seed, a.lradj, a.epochs]
    out_p = os.path.join(raw, f"{a.tag}.jsonl")
    if os.path.exists(out_p):
        for ln in open(out_p):
            r = json.loads(ln)
            if r.get("returncode") == 0 and [r.get("dataset"), r.get("horizon"),
                    r.get("method"), r.get("seed"), r.get("lradj"),
                    r.get("epochs")] == rkey:
                print("SKIP done", rkey)
                return 0
    claims = os.path.join(raw, "claims", a.tag)
    os.makedirs(claims, exist_ok=True)
    claim = os.path.join(claims, "_".join(str(x) for x in rkey))
    try:
        os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print("SKIP claimed", rkey)
        return 0
    if a.method == "TimeKAN":
        cmd, mid = timekan_cmd(a)
        cwd = TIMEKAN
    else:
        cmd, mid = build_cmd(a)
        cwd = TSLIB
    th = str(a.threads)
    env = dict(os.environ, MINIMAL_KAN_SRC=SRC, OMP_NUM_THREADS=th,
               MKL_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th,
               VECLIB_MAXIMUM_THREADS=th, NUMEXPR_NUM_THREADS=th,
               TML11_THREADS=th, PYTHONHASHSEED=str(a.seed))
    t0 = time.time()
    # Live progress log (2026-10-22): stdout is streamed line by line, with a
    # wall-clock stamp, to raw/logs/live/<mid>.log and flushed, so per-epoch
    # progress (TSLib "iters"/"Epoch: N cost time"/"Vali Loss" lines) is visible
    # while the run is going. Training command and environment are unchanged.
    live = os.path.join(logs, "live")
    os.makedirs(live, exist_ok=True)
    live_p = os.path.join(live, mid + ".log")
    err_p = os.path.join(live, mid + ".stderr")
    out_lines = []
    with open(live_p, "w") as lf, open(err_p, "w") as ef:
        lf.write(f"# start {time.strftime('%Y-%m-%d %H:%M:%S')} " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=ef, text=True, bufsize=1)
        for line in proc.stdout:
            out_lines.append(line)
            lf.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {line}")
            lf.flush()
        rc = proc.wait()
        lf.write(f"# end {time.strftime('%Y-%m-%d %H:%M:%S')} rc={rc}\n")
    wall = time.time() - t0
    stdout = "".join(out_lines)
    with open(err_p) as ef:
        stderr = ef.read()

    class _PR:  # keeps the record code below unchanged
        returncode = rc
    pr = _PR()
    pr.stdout, pr.stderr = stdout, stderr
    log = pr.stdout + "\n--- STDERR ---\n" + pr.stderr
    with open(os.path.join(logs, mid + ".log"), "w") as f:
        f.write(" ".join(cmd) + "\n" + log)
    rec = dict(tag=a.tag, dataset=a.dataset, horizon=a.horizon,
               method=a.method, seed=a.seed, lradj=a.lradj, epochs=a.epochs,
               returncode=pr.returncode, wall_s=round(wall, 1),
               tslib_commit=(TIMEKAN_COMMIT if a.method == "TimeKAN" else TSLIB_COMMIT), **parse_log(pr.stdout))
    with open(os.path.join(raw, f"{a.tag}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
    if pr.returncode != 0:
        os.remove(claim)  # allow a retry of a failed run
    return pr.returncode


if __name__ == "__main__":
    sys.exit(main())
