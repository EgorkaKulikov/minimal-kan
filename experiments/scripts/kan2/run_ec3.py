"""EC3 runner (plan experiment-plan-EC-p3.md, -p5.md v4): one JSON per part raw/EC3-<part>.json,
rewritten after every run; resume skips (target, arch, variant, seed) already present.
usage: run_ec3.py --part P [--targets ..] [--archs 221 241 | 21] [--vars ..] [--seeds 1-10] [--out F]
       run_ec3.py ... --save-edges   # A-32 post hoc: first-layer edge values on 201 uniform points of
                                     # each input interval -> raw/EC3x-<part>.npz, records -> raw/EC3x-<part>.json
       run_ec3.py --calib   # (i) D on exact components (code check) and D_floor(B), no training"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es5_train as T                                    # noqa: E402  threads, train, stamp
import es5_models as M                                   # noqa: E402
import ec3_common as C                                   # noqa: E402
import ec3_nets as N                                     # noqa: E402
import ec3_io as IO                                      # noqa: E402

ARCH = {"21": 1, "221": 2, "241": 4}
DET = ("spec-i",)
NE = 201                                                  # --save-edges: points per input interval (A-32)


def edges1(L1, w):
    """First-layer edge values (A-32): array [q, p, i] = edge q <- input p at linspace(DOM[p], NE)[i]."""
    return np.stack([np.stack([C.edge(L1, q, p, torch.linspace(*C.DOM[p], NE, dtype=C.DT))
                               for p in range(len(C.DOM))]) for q in range(w)])


def save_npz(path, arrs):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrs)
    tmp.replace(path)


def allowed(tg, arch, var):
    w = ARCH[arch]
    if w == 1:
        return var in ("spec", "spec+0.05", "spec-0.05", "B")
    if tg == "add":
        return False
    if var in N.COMP or var == "oracle":
        return w == 2 and (var != "oracle" or tg in ("sepE", "comp"))
    return True


def one(tg, arch, var, seed, Xtr, Xte, lohi, keep=None):
    w, ts = ARCH[arch], time.time()
    det = var in DET or w == 1
    rec = dict(exp="EC3", target=tg, arch="[2,1]" if w == 1 else f"[2,{w},1]", variant=var,
               delta=N.VARS[var][1], seed=None if det else seed,
               replicate_kind="none" if det else "seeds", status="ok", error=None)
    try:
        net, pb = N.build(tg, w, var, seed, Xtr, *(lohi or (None, None)))
        L1 = net.core if w == 1 else net.core[0]
        if w > 1:
            rec["D_init"] = C.D_metric(L1, w, tg)["D"]            # (iii) null at initialisation
            if not det:
                rec["loss_final"], rec["n_step_calls"] = T.train(net, Xtr, pb.u(Xtr), 1)
        rec.update(M.metrics(net, pb, Xte, Xtr, lohi))
        rec.update(C.D_metric(L1, w, tg))
        if w > 1:
            rec["D_2"] = IO.D2(net, w, tg, rec["S_star"], Xte)
        fl, by = C.D_floor(tg, w)
        rec.update(D_floor=fl, D_floor_by_S=by, q=rec["D"] / fl, success=rec["E"] <= C.OK_E)
        if keep is not None:                                    # --save-edges (A-32)
            keep[0] = edges1(L1, w)
    except Exception as ex:                                     # noqa: BLE001
        rec.update(status="error", error=repr(ex))
    rec["t_sec"], rec["t_kind"] = time.time() - ts, "wall_clock"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part")
    ap.add_argument("--targets", nargs="+", default=["sep", "sepE", "comp"])
    ap.add_argument("--archs", nargs="+", default=["221", "241"])
    ap.add_argument("--vars", nargs="+", default=["spec", "spec+0.05", "spec-0.05", "B"])
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--out")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--save-edges", action="store_true")
    a = ap.parse_args()
    if a.calib:
        print(f"CALIB (i) synthetic exact components: max D = {IO.calib_synth():.3e}")
        for tg in ("sep", "sepE", "comp"):
            print(f"D_floor(B) {tg} [2,4,1]: %.3e by S %s" % C.D_floor(tg, 4))
        return
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    out = Path(a.out) if a.out else T.RAW / f"EC3{'x' if a.save_edges else ''}-{a.part}.json"
    if a.save_edges and not out.name.startswith("EC3x-"):
        ap.error("--save-edges writes EC3x-*.json only (EC3-*.json are not overwritten)")
    npz, arrs = (out.with_suffix(".npz") if a.save_edges else None), {}
    if npz and npz.exists():
        with np.load(npz) as z:
            arrs = dict(z)
    doc = json.loads(out.read_text()) if out.exists() else dict(exp="EC3", part=a.part, records=[])
    done = {(r["target"], r["arch_key"], r["variant"], r["seed_key"]) for r in doc["records"]}
    Xtr, Xte = IO.data()
    for tg in a.targets:
        for arch in a.archs:
            lohi = N.interval(tg, ARCH[arch], Xtr) if ARCH[arch] > 1 else None
            for var in [v for v in a.vars if allowed(tg, arch, v)]:
                for s in ([0] if var in DET or arch == "21" else seeds):
                    if (tg, arch, var, s) in done:
                        continue
                    keep = [None] if npz else None
                    r = one(tg, arch, var, s, Xtr, Xte, lohi, keep)
                    r.update(arch_key=arch, seed_key=s, interval2=lohi)
                    if keep and keep[0] is not None:              # A-32: arrays in npz, path + key in JSON
                        k = f"{tg}_{arch}_{var}_s{s}"
                        arrs[k] = keep[0]
                        save_npz(npz, arrs)
                        r.update(edges_npz=os.path.relpath(npz, _P.REPO), edges_key=k)
                    doc["records"].append(r)
                    IO.write(out, doc)
                    g = lambda k: float("nan") if r.get(k) is None else r[k]  # noqa: E731
                    print(f"{tg} {arch} {var} s{s} E={g('E'):.2e} D={g('D'):.2e} S*={r.get('S_star')} "
                          f"Dfl={g('D_floor'):.2e} q={g('q'):.2e} D2={g('D_2'):.2e} D0={g('D_init'):.2e} "
                          f"t={r['t_sec']:.1f}s {r['status']} {r['error'] or ''}", flush=True)
    doc["protocol"] = dict(T.protocol(1), plan="experiment-plan-EC-p3/p5 v4", ok_E=C.OK_E,
                           npt=C.NPT, dead_rms=C.DEAD, intervals_quadratic=C.N_INT,
                           coeffs_per_edge=C.N_INT + 2, intervals_cubic=C.N_INT - 1,
                           cheb_degree=C.N_INT + 1, rbf_m=C.N_INT + 2, seeds=seeds)
    if npz:
        doc["protocol"].update(edges_npz=os.path.relpath(npz, _P.REPO), edges_npt=NE,
                               edges_layout="[q, p, i]: first-layer edge q <- input p at linspace(DOM[p], 201)[i]",
                               edges_note="A-32 post hoc rerun, outside the frozen plan")
    doc["stamp"] = T.stamp("python " + " ".join(sys.argv), f"{seeds[0]}..{seeds[-1]}", files=IO.FILES)
    doc["torch_num_threads"] = torch.get_num_threads()
    IO.write(out, doc)
    print("WROTE", out, "records", len(doc["records"]))


if __name__ == "__main__":
    main()
