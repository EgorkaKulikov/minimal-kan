"""Scout D2 blocks. usage: python d2blocks.py <block> <seed>; block in {check, 1d, 2d1, 2d5}"""
import json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2core import *
from d2run import *

OUT = os.path.join(HERE, "raw"); os.makedirs(OUT, exist_ok=True)
K1 = 25


def val_split(X, y):
    n = int(0.8 * len(y)); return X[:n], y[:n], X[n:], y[n:]


def block_1d(seed):
    res = {}
    for tn, f in F1D.items():
        sc = scale1(f); fy = lambda X: f(X[:, 0]) / sc
        data = []
        for t in range(4):
            Xtr, Xte = task_data(seed, t, 1); data.append((Xtr, fy(Xtr), Xte, fy(Xte)))
        Xa, ya, Xb, yb = val_split(data[0][0], data[0][1])
        shapes = {m: select1d(m, K1, Xa[:, 0], ya, Xb[:, 0], yb) for m in METHODS}
        for m in METHODS:
            make = lambda m=m: Edge1(m, K1, shapes[m], seed)
            for remedy in ("naive", "replay"):
                res[f"{tn}|{m}|{remedy}"] = metrics(run_sequence(make, data, remedy)) | {"shape": shapes[m]}
            # EWC: lambda by ACC on validation split of all tasks (here: held-out 20 % of train of every task)
            lamf = os.path.join(OUT, f"lam_{tn}_{m}.json")
            if seed == 1:
                best = None
                for lam in (1.0, 10.0, 100.0):
                    dval = [(d[0][:800], d[1][:800], d[0][800:], d[1][800:]) for d in data]
                    acc = metrics(run_sequence(make, dval, "ewc", lam))["ACC"]
                    if best is None or acc < best[0]:
                        best = (acc, lam)
                json.dump(best[1], open(lamf, "w")); lam_sel = best[1]
            else:
                lam_sel = json.load(open(lamf)) if os.path.exists(lamf) else 10.0
            res[f"{tn}|{m}|ewc"] = metrics(run_sequence(make, data, "ewc", lam_sel)) | {"lam": lam_sel}
        # ms-resel arm: reselect space per task, re-express current function by LSQ on dense grid
        def resel(model, i, data=data):
            Xa, ya, Xb, yb = val_split(data[i][0], data[i][1])
            sh = select1d("ms", K1, Xa[:, 0], ya, Xb[:, 0], yb)
            new = Edge1("ms", K1, sh, seed)
            g = np.linspace(-1, 1, 4001)
            with torch.no_grad():
                yg = model(torch.as_tensor(g[:, None], dtype=DT)).numpy()
                c = np.linalg.lstsq(npfeat("ms", K1, sh, g), yg, rcond=None)[0]
                new.c.copy_(torch.as_tensor(c, dtype=DT))
            return new
        res[f"{tn}|ms_resel|naive"] = metrics(run_sequence(lambda: Edge1("ms", K1, shapes["ms"], seed), data, "naive",
                                                           reselect=resel))
        # MLP with ~25 parameters
        for remedy in ("naive", "replay"):
            res[f"{tn}|mlp|{remedy}"] = metrics(run_sequence(lambda: mlp(1, K1, seed)[0], data, remedy))
        print("1d", tn, seed, flush=True)
    return res


def block_2d(seed, arch):
    res = {}
    K = 25 if arch == "21" else 12
    for tn, f in F2D.items():
        sc = scale2(f); fy = lambda X: f(X[:, 0], X[:, 1]) / sc
        data = []
        for t in range(4):
            Xtr, Xte = task_data(seed, t, 2); data.append((Xtr, fy(Xtr), Xte, fy(Xte)))
        Xa, ya, Xb, yb = val_split(data[0][0], data[0][1])
        for m in METHODS:
            # fix 2026-10-22: Fourier features have odd size 2*floor((K-1)/2)+1; with even K (=12 in [2,5,1])
            # it returned K-1 features and the [2,5,1] run crashed. Use the largest odd K_m <= K for Fourier.
            Km = K - 1 if (m == "four" and K % 2 == 0) else K
            shp = select2d(m, Km, Xa, ya, Xb, yb)
            Cls = KAN21 if arch == "21" else KAN251
            make = lambda m=m, shp=shp, Km=Km: Cls(m, Km, shp, seed)
            npar = sum(p.numel() for p in make().parameters())
            remedies = ("naive", "replay", "ewc") if arch == "21" else ("naive", "replay")
            for remedy in remedies:
                lam = 10.0
                res[f"{tn}|{m}|{remedy}"] = metrics(run_sequence(make, data, remedy, lam)) | {"shape": shp, "npar": npar}
        npar_ref = res[f"{tn}|ms|naive"]["npar"]
        for remedy in ("naive", "replay"):
            net, w = mlp(2, npar_ref, seed)
            res[f"{tn}|mlp|{remedy}"] = metrics(run_sequence(lambda: mlp(2, npar_ref, seed)[0], data, remedy)) | {"width": w}
        print("2d" + arch, tn, seed, flush=True)
    return res


if __name__ == "__main__":
    blk = sys.argv[1]
    if blk == "check":
        check_feats()
    else:
        seed = int(sys.argv[2]); t0 = time.time()
        r = block_1d(seed) if blk == "1d" else block_2d(seed, blk[2:])
        json.dump(r, open(os.path.join(OUT, f"{blk}_s{seed}.json"), "w"))
        print("time", round(time.time() - t0, 1), flush=True)
    print("DONE", blk, sys.argv[2] if len(sys.argv) > 2 else "", flush=True)
