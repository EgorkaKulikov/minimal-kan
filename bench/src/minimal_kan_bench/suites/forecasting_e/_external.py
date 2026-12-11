"""External forecasting code (TSLib, TimeKAN) as a dependency: commands, scratch tree, log parsing.

TSLib (thuml/Time-Series-Library @ 4e938a1) and TimeKAN (huangst21/TimeKAN @ 3a7c366) are NOT part of the
bench: they are checked out by ``tools/setup_tslib.sh`` into ``third_party/`` with the patches of the former
experiment (``experiments/paper-ml/T-ML-11/patches/``) and their Python requirements come from the extra
``tslib`` of the repository.  This module only builds the command lines of the former runner
``run_tml11.py`` (``build_cmd``, ``timekan_cmd``, ``BASELINE_HP``, ``_TK`` verbatim) and parses the log
(``parse_log`` verbatim).

Arms A-D: TSLib is run from a scratch tree (``scratch_tslib``) = symlinks to the pinned, patched checkout
except ``models/``, which is a copy whose ``CalendarKAN.py`` is replaced by ``tslib_shim/CalendarKAN.py``
(the bench model on ``minimal_kan.nn``).  The training loop, data pipeline, split, test windows, metrics and
seed patch stay the ones of the pinned TSLib.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

TSLIB_COMMIT = "4e938a1767106324dd753b2a44832bf870a0252e"
TIMEKAN_COMMIT = "3a7c366a9e8547fd8840c5d27f25ee3e30615e33"
DATA = {"ETTh1": ("ETTh1.csv", "h"), "ETTm1": ("ETTm1.csv", "t")}
# The fixed ETT test split contains four 30-day months. The history
# overlaps the preceding split, but every forecast target lies in test.
TEST_LENGTH = {"ETTh1": 2880, "ETTm1": 11520}


def valid_error(v):
    return isinstance(v, (int, float)) and math.isfinite(v) and v >= 0


def expected_windows(dataset, horizon):
    return TEST_LENGTH[dataset] - horizon + 1
ARMS = ("A", "B", "C", "D")
SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tslib_shim", "CalendarKAN.py")

# Official ETT scripts of the pinned commit for DLinear and PatchTST; iTransformer: its own official
# scripts (former run_tml11.py, comment there).
BASELINE_HP = {
    "DLinear": lambda d, H: [],
    "iTransformer": lambda d, H: (lambda w: ["--d_model", w, "--d_ff", w])(
        {"ETTh1": "256" if H in (96, 192) else "512", "ETTm1": "128"}[d]),
    "PatchTST": lambda d, H: {
        ("ETTh1", 96): ["--e_layers", "1", "--n_heads", "2"],
        ("ETTh1", 192): ["--e_layers", "1", "--n_heads", "8"],
        ("ETTh1", 336): ["--e_layers", "1", "--n_heads", "8"],
        ("ETTh1", 720): ["--e_layers", "1", "--n_heads", "16"],
        ("ETTm1", 96): ["--e_layers", "1", "--n_heads", "2", "--batch_size", "32"],
        ("ETTm1", 192): ["--e_layers", "3", "--n_heads", "2", "--batch_size", "128"],
        ("ETTm1", 336): ["--e_layers", "1", "--n_heads", "4", "--batch_size", "128"],
        ("ETTm1", 720): ["--e_layers", "3", "--n_heads", "4", "--batch_size", "128"]}[(d, H)],
}
_TK = {  # TimeKAN official per-cell scripts: (e_layers, ds_layers, lr, batch, begin_order, epochs, patience)
    ("ETTh1", 96): (2, 2, 0.01, 128, 0, 10, 10),
    ("ETTh1", 192): (2, 1, 0.01, 128, 0, 10, 10),
    ("ETTh1", 336): (2, 2, 0.01, 128, 0, 10, 10),
    ("ETTh1", 720): (2, 3, 0.01, 128, 1, 10, 10),
    ("ETTm1", 96): (2, 2, 0.005, 32, 1, 10, 10),
    ("ETTm1", 192): (2, 2, 0.01, 32, 1, 10, 10),
    ("ETTm1", 336): (3, 2, 0.01, 32, 1, 10, 10),
    ("ETTm1", 720): (2, 3, 0.01, 16, 1, 10, 10),
}


class _Args:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def timekan_cmd(a) -> Tuple[List[str], str]:
    path, freq = DATA[a.dataset]
    e, ds, lr, bs, bo, ep, pat = _TK[(a.dataset, a.horizon)]
    mid = f"{a.tag}_{a.dataset}_{a.horizon}_TimeKAN_s{a.seed}"
    cmd = [a.python, "-u", "run.py", "--task_name", "long_term_forecast",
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


def build_cmd(a) -> Tuple[List[str], str]:
    path, freq = DATA[a.dataset]
    model = "CalendarKAN" if a.method in ARMS else a.method
    mid = f"{a.tag}_{a.dataset}_{a.horizon}_{a.method}_s{a.seed}_{a.lradj}{a.epochs}"
    cmd = [a.python, "-u", "run.py",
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
        cmd += ["--kan_arm", a.method, "--learning_rate", "0.0001", "--batch_size", "32"]
    else:
        hp = BASELINE_HP[a.method](a.dataset, a.horizon)
        if "--e_layers" not in hp:
            hp = ["--e_layers", "2"] + hp
        cmd += hp
    return cmd, mid


def parse_log(text: str) -> Dict[str, Any]:
    n_test = re.findall(r"^test (\d+)$", text, re.M)
    scores = re.findall(r"mse:\s*([^,\s]+),\s*mae:\s*(\S+)", text)
    nparams = re.findall(r"^PARAMS (\d+)$", text, re.M)
    vali = re.findall(r"Vali Loss:\s*(\S+)", text)
    epochs = re.findall(r"^Epoch: (\d+) cost time", text, re.M)
    def number(v):
        try:
            return float(v)
        except ValueError:
            return float("nan")

    mse, mae = (tuple(map(number, scores[-1])) if scores else (None, None))
    validation = [number(v) for v in vali]
    invalid = not (valid_error(mse) and valid_error(mae)) or any(not valid_error(v) for v in validation)
    return dict(n_test=int(n_test[-1]) if n_test else None,
                mse=mse, mae=mae, params=int(nparams[-1]) if nparams else None,
                vali_last=vali[-1] if vali else None,
                vali_min=min((v for v in validation if valid_error(v)), default=None),
                epochs_run=int(epochs[-1]) if epochs else 0, nan=invalid)


# --------------------------------------------------------------------------- scratch tree and one run
_OUTPUT_DIRS = ("results", "test_results", "checkpoints", "result_long_term_forecast.txt", ".git")


def check_checkout(path: str, commit: str) -> None:
    """The pinned checkout must exist (``tools/setup_tslib.sh``); raise a clear error otherwise."""
    if not os.path.isfile(os.path.join(path, "run.py")):
        raise RuntimeError(f"{path}: no checkout; run `bash tools/setup_tslib.sh` (extra [tslib] needed)")
    try:
        head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(f"{path}: not a git checkout ({e})") from None
    if head != commit:
        raise RuntimeError(f"{path}: at {head[:7]}, expected the pinned commit {commit[:7]}")


def scratch_tree(src: str, dst: str, shim: bool) -> str:
    """dst = symlinks to the entries of ``src`` (the pinned, patched checkout) except its output
    directories; with ``shim``, ``models/`` is copied and its CalendarKAN.py replaced by the bench shim."""
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if name in _OUTPUT_DIRS or (shim and name == "models"):
            continue
        if name.endswith(".py"):     # copied: Python puts the REAL directory of the script on sys.path
            shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
        else:
            os.symlink(os.path.join(src, name), os.path.join(dst, name))
    if shim:
        shutil.copytree(os.path.join(src, "models"), os.path.join(dst, "models"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(SHIM, os.path.join(dst, "models", "CalendarKAN.py"))
    return dst


def _checkout(root: str, method: str) -> str:
    return os.path.join(root, "third_party", "TimeKAN" if method == "TimeKAN" else "Time-Series-Library")


def input_paths(root: str, dataset: str, method: str) -> tuple[str, ...]:
    src = _checkout(root, method)
    code = [os.path.join(src, "*.py")]
    for name in ("data_provider", "exp", "layers", "models", "utils"):
        code.append(os.path.join(src, name, "**", "*.py"))
    return (os.path.join(src, "dataset", "ETT-small", DATA[dataset][0]), *code)


def run_one(root: str, dataset: str, horizon: int, method: str, seed: int, lradj: str = "type1",
            epochs: int = 10, threads: int = 2, tag: str = "bench", log_dir: Optional[str] = None
            ) -> Dict[str, Any]:
    """One former run (dataset, H, method, seed, lradj, epochs) -> the former raw row (without tag)."""
    timekan = method == "TimeKAN"
    src = _checkout(root, method)
    check_checkout(src, TIMEKAN_COMMIT if timekan else TSLIB_COMMIT)
    with tempfile.TemporaryDirectory(prefix="mkb_tml11_") as tmp:
        cwd = scratch_tree(src, os.path.join(tmp, "tree"), shim=method in ARMS)
        a = _Args(dataset=dataset, horizon=int(horizon), method=method, seed=int(seed), lradj=lradj,
                  epochs=int(epochs), tag=tag, python=sys.executable, ckpt=os.path.join(tmp, "ckpt") + "/")
        cmd, mid = timekan_cmd(a) if timekan else build_cmd(a)
        th = str(int(threads))
        env = dict(os.environ, OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th,
                   VECLIB_MAXIMUM_THREADS=th, NUMEXPR_NUM_THREADS=th, TML11_THREADS=th,
                   PYTHONHASHSEED=str(int(seed)))
        env.pop("MINIMAL_KAN_SRC", None)
        if method in ARMS:
            # The shim must import the same packages fingerprinted by the parent.
            from ...provenance import execution_sources
            paths = [str(path.parent) for path in execution_sources().values()]
            env["PYTHONPATH"] = os.pathsep.join(paths + [env["PYTHONPATH"]] if env.get("PYTHONPATH") else paths)
        t0 = time.time()
        pr = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        wall = time.time() - t0
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, mid + ".log"), "w", encoding="utf-8") as fh:
            fh.write(" ".join(cmd) + "\n" + pr.stdout + "\n--- STDERR ---\n" + pr.stderr)
    if pr.returncode != 0:
        raise RuntimeError(f"{mid}: rc={pr.returncode}\n{pr.stderr[-2000:]}")
    parsed = parse_log(pr.stdout)
    if parsed["nan"] or parsed["n_test"] != expected_windows(dataset, horizon):
        raise RuntimeError(f"{mid}: invalid forecasting metrics or test window count: {parsed}")
    if not isinstance(parsed["params"], int) or parsed["params"] <= 0:
        raise RuntimeError(f"{mid}: missing or invalid parameter count")
    return dict(dataset=dataset, horizon=int(horizon), method=method, seed=int(seed), lradj=lradj,
                epochs=int(epochs), returncode=pr.returncode, wall_s=round(wall, 1),
                tslib_commit=TIMEKAN_COMMIT if timekan else TSLIB_COMMIT, **parsed)
