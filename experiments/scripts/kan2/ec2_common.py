"""EC2 common (plan experiment-plan-EC-p2.md v4; A-26, A-29, A-31): configurations, tau, data, E_test,
repro stamp. Networks and init (ml-13): ec2_nets (size split, files <=5 KB)."""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json, subprocess, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ec1_common as G                                   # noqa: E402  1D targets, test grids
import es5_models as M                                   # noqa: E402
import es5_train as T5                                   # noqa: E402
from es5_problems import Problem, DT, SEED_DATA, N_TR   # noqa: E402,F401

RAW, REPO = _P.RAW, _P.REPO
CFG1 = {"f2e2": "f2:0.01", "ET15": "ET:1,5", "EP27": "EP:2,7"}       # [1,1]
CFG2 = {"P1k2": ("P1", 2), "P2m2": ("P2", 2)}                        # [2,R,1], ES5 targets
TAU2 = {"P1k2": 2 * 2.79e-4, "P2m2": 2 * 4.44e-3}                    # A-26: ES5-summary.txt:L77, :L80
VAR1 = ["B", "theta", "interp", "spec", "spec_hat", "CB3", "CHEB", "RBF", "FOURIER"]
VAR2 = ["B", "theta", "interp", "spec", "CB3", "CHEB", "RBF", "FOURIER", "mlp"]
SEEDS = {1: [1, 2, 3], 2: list(range(1, 11))}                       # A-11
NINT = {1: 10, 2: M.N1}                                              # 12 / 8 coefficients per edge


def _ec1(tag, hat=False):
    return json.load(open(RAW / ("EC1-%s%s.json" % (tag, "-hat" if hat else ""))))["pairs"]


def theta_hat(tag):
    """theta-hat of EC1 (frozen): record N=12 of EC1-<tag>-hat.json."""
    return [r for r in _ec1(tag, True)[0]["records"] if r["N"] == 12][0]["th"]


def tau1(tag):
    """A-29 (g), ml-7: max(2 min E_lsq(N_par=12), 1e-12) over non-oracle EC1 variants (theta*; theta-hat on
    ET, EP excluded; FOURIER has no N=12 level)."""
    ps = _ec1(tag) + (_ec1(tag, True) if tag.startswith("f2") else [])
    src = {p["par"]: r["E"] for p in ps if p["par"] in ("B", "CB3", "CHEB", "RBF", "FOURIER", "spec_hat")
           for r in p["records"] if r["N"] == 12 and not r["aux"]}
    return max(2 * min(src.values()), 1e-12), src


def setup(cfg):
    if cfg in CFG1:
        Tg = G.target(CFG1[cfg])
        a, b = Tg["a"], Tg["b"]
        t = a + (b - a) * torch.rand(N_TR, generator=torch.Generator().manual_seed(SEED_DATA), dtype=DT)
        tt = torch.as_tensor(G.grids_for(Tg)[1], dtype=DT)
        f = lambda x: torch.as_tensor(np.asarray(Tg["f"](x.numpy()), float), dtype=DT)  # noqa: E731
        tau, src = tau1(cfg)
        return dict(d=1, T=Tg, Xtr=t[:, None], ytr=f(t), Xte=tt[:, None], yte=f(tt), tau=tau, tau_src=src)
    pb = Problem(*CFG2[cfg])
    assert pb.R == 1 and M.N1 == M.N2 == 6, "A-31 (c): R, n as in ES5"
    Xtr, Xte = pb.train_points(), pb.test_grid()
    return dict(d=2, pb=pb, Xtr=Xtr, ytr=pb.u(Xtr), Xte=Xte, yte=pb.u(Xte), lohi=M.interval2(pb, Xtr),
                tau=TAU2[cfg], tau_src="A-26")


def err(net, S):
    with torch.no_grad():
        return float(torch.linalg.norm(net(S["Xte"]).reshape(-1) - S["yte"]) / torch.linalg.norm(S["yte"]))


_ST = {}


def stamp(cmd, seeds):
    if cmd not in _ST:
        fs = [str(HERE / f) for f in ("ec2_common.py", "ec2_nets.py", "run_ec2.py", "ec2_timing.py",
                                      "es5_models.py", "es5_train.py", "es5_problems.py", "ec1_common.py")]
        fs += sorted(str(p) for p in (_P.SRC / "kan2").glob("*.py"))
        r = subprocess.run([sys.executable, str(REPO / "tools/repro_stamp.py"), "--json", "--packages",
                            "torch,numpy", "--seeds", seeds, "--command", cmd, "--files", *fs],
                           cwd=REPO, capture_output=True, text=True)
        try:
            _ST[cmd] = json.loads(r.stdout)
        except ValueError:
            _ST[cmd] = {"error": r.stderr[-1000:], "returncode": r.returncode}
    return dict(_ST[cmd], torch_num_threads=torch.get_num_threads())
