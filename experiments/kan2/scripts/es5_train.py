"""ES5 training core (plan experiment-plan-ES5*.md §2, §5, §7): variant builders, random
init N(0,0.1^2), Adam + LBFGS protocol (B2), one record per run, repro stamp."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es5_problems import N_TR, SEED_DATA, N_TEST          # noqa: E402
import es5_models as M                                    # noqa: E402

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
KAN2, REPO = _P.REPO, _P.REPO
RAW = _P.RAW
FILES = ([str(HERE / f) for f in ("es5_problems.py", "es5_models.py", "es5_train.py",
                                  "run_es5.py")]
         + sorted(str(p) for p in (KAN2 / "src" / "minimal_kan" / "kan2").glob("*.py")))
VARIANTS = {"spec": ("A3-spec", "rand"), "spec-i": ("A3-spec", "i"), "B": ("A3-B", "rand"),
            "B-i": ("A3-B", "i"), "cub": ("KAN-cub", "rand"), "mlp": ("MLP", "rand"),
            "A1": ("A1", "lsq")}
GROUPS = {"det": "spec-i,B-i,A1"}          # deterministic start points: one run each
DETERMINISTIC = ("spec-i", "B-i", "A1")
ADAM_STEPS, ADAM_LR, LBFGS_CALLS, INIT_STD = 3000, 1e-3, 25, 0.1
LBFGS_KW = dict(lr=1.0, max_iter=20, max_eval=25, history_size=100, tolerance_grad=0.0,
                tolerance_change=0.0, line_search_fn="strong_wolfe")


@torch.no_grad()
def rand_init(net, seed):
    """N(0, 0.1^2) on all trainable coefficients, one generator per seed (ml-rule 13)."""
    g = torch.Generator().manual_seed(int(seed))
    for p in net.parameters():
        if p.requires_grad:
            p.copy_(INIT_STD * torch.randn(p.shape, generator=g, dtype=p.dtype))


def build(var, pb, Xtr, lo2, hi2, seed):
    arch, init = VARIANTS[var]
    if arch == "A1":
        return M.fit_a1(pb, Xtr)
    if init == "i":
        return M.s6a(pb, arch == "A3-spec", Xtr, lo2, hi2)
    if arch == "MLP":
        torch.manual_seed(int(seed))
        return M.mlp(pb, M.n_params(M.kan_a3(pb, False, lo2, hi2)))
    net = (M.kan_cub(pb, lo2, hi2, seed) if arch == "KAN-cub"
           else M.kan_a3(pb, arch == "A3-spec", lo2, hi2))
    rand_init(net, seed)
    return net


def train(net, X, y, mult):
    """Adam ADAM_STEPS*mult full-batch steps, then exactly LBFGS_CALLS*mult LBFGS step calls."""
    def loss_fn():
        return torch.mean((net(X).reshape(-1) - y) ** 2)
    opt = torch.optim.Adam(net.parameters(), lr=ADAM_LR)
    for _ in range(ADAM_STEPS * mult):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    opt = torch.optim.LBFGS(net.parameters(), **LBFGS_KW)

    def closure():
        opt.zero_grad()
        lv = loss_fn()
        lv.backward()
        return lv
    calls = 0
    for _ in range(LBFGS_CALLS * mult):
        opt.step(closure)
        calls += 1
    with torch.no_grad():
        return float(loss_fn()), calls


def run_one(var, pb, Xtr, Xte, lo2, hi2, seed, mult):
    arch, init = VARIANTS[var]
    det, ts = var in DETERMINISTIC, time.time()
    lohi = None if arch in ("A1", "MLP") else (lo2, hi2)
    m, st, err, lf, nc, e0 = {}, "ok", None, None, 0, None
    try:
        net = build(var, pb, Xtr, lo2, hi2, seed)
        if arch != "A1":
            if init == "i":
                e0 = M.metrics(net, pb, Xte, Xtr, lohi)["E"]
            lf, nc = train(net, Xtr, pb.u(Xtr), mult)
            if not math.isfinite(lf):
                raise FloatingPointError(f"loss_final={lf}")
        m = M.metrics(net, pb, Xte, Xtr, lohi)
        if not all(math.isfinite(v) for v in m.values() if isinstance(v, float)):
            raise FloatingPointError(f"non-finite metrics {m}")
    except Exception as ex:                                # noqa: BLE001
        m, st, err = {}, "error", repr(ex)
    oor = None if m.get("oor_frac") is None else m["oor_frac"] > 0.01
    return dict(
        exp="ES5", task=pb.task, param=pb.par, arch=arch, variant=var,
        init=init + ("+train" if init == "i" else ""), seed=None if det else seed, mode="a",
        budget=None if arch == "A1" else f"x{mult}",
        replicate_kind="none" if det else "seeds", n1=None if arch == "MLP" else 8,
        n2=None if arch in ("A1", "MLP") else 8, **m, oor=oor, E_init=e0, loss_final=lf,
        adam_steps=0 if arch == "A1" else ADAM_STEPS * mult, n_step_calls=nc,
        t_sec=time.time() - ts, t_kind="wall_clock", status=st, error=err,
        interval2=None if lohi is None else [lo2, hi2])


def stamp(cmd, seeds, out=None, files=FILES):
    a = [sys.executable, str(REPO / "tools" / "repro_stamp.py"), "--json",
         "--packages", "torch,numpy,sympy", "--seeds", seeds, "--command", cmd]
    if out:
        a += ["--out", str(out)]
    r = subprocess.run(a + ["--files", *files], cwd=REPO, capture_output=True, text=True)
    if out:
        return r.returncode
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"error": r.stderr[-2000:], "returncode": r.returncode}


def protocol(mult):
    return dict(torch_num_threads=torch.get_num_threads(), stochastic=True, noise_floor=1e-13,
                mode="a", loss="MSE on training points", n_tr=N_TR, seed_data=SEED_DATA,
                n_test=f"{N_TEST}x{N_TEST}", adam_steps=ADAM_STEPS * mult, adam_lr=ADAM_LR,
                lbfgs=LBFGS_KW, lbfgs_step_calls=LBFGS_CALLS * mult, init_std=INIT_STD,
                intervals_quadratic=M.N1, intervals_cubic=M.N_CUB, coeffs_per_edge=8,
                margin2=M.MARGIN, budget=f"x{mult}")
