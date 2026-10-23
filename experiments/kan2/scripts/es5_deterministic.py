"""ES5 step 1: deterministic variants A3-spec(i), A3-B(i), A1-lsq, 12 configurations
(plan experiment-plan-ES5*.md) -> experiments/kan2/raw/ES5-deterministic.json (+ .stamp.json)."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from es5_problems import CONFIGS, Problem, N_TR, SEED_DATA, N_TEST   # noqa: E402
import es5_models as M                                               # noqa: E402

torch.set_num_threads(1)
KAN2, REPO = _P.REPO, _P.REPO
RAW = _P.RAW
OUT = RAW / "ES5-deterministic.json"
CMD = ("perl -e 'alarm shift; exec @ARGV' 240 python3 "
       "experiments/kan2/scripts/es5_deterministic.py")
FILES = ([str(HERE / f) for f in ("es5_problems.py", "es5_models.py", "es5_deterministic.py")]
         + sorted(str(p) for p in (KAN2 / "src" / "minimal_kan" / "kan2").glob("*.py")))


def stamp(files, out=None):
    cmd = [sys.executable, str(REPO / "tools" / "repro_stamp.py"), "--json",
           "--packages", "torch,numpy,sympy", "--seeds", "none (deterministic; data seed 12345)",
           "--command", CMD]
    if out:
        cmd += ["--out", str(out)]
    r = subprocess.run(cmd + ["--files", *files], cwd=REPO, capture_output=True, text=True)
    if out:
        return r.returncode
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"error": r.stderr[-2000:], "returncode": r.returncode}


def main():
    t0 = time.time()
    recs = []
    for task, par in CONFIGS:
        pb = Problem(task, par)
        Xtr, Xte = pb.train_points(), pb.test_grid()
        split = float((pb.u(Xte) - pb.usplit(Xte)).abs().max())
        lo2, hi2 = M.interval2(pb, Xtr)
        bh = pb.beta_h(M.N1)
        builds = (("A3-spec", "i", lambda: M.s6a(pb, True, Xtr, lo2, hi2)),
                  ("A3-B", "i", lambda: M.s6a(pb, False, Xtr, lo2, hi2)),
                  ("A1", "lsq", lambda: M.fit_a1(pb, Xtr)))
        for arch, init, build in builds:
            ts = time.time()
            try:
                net = build()
                m = M.metrics(net, pb, Xte, Xtr, None if arch == "A1" else (lo2, hi2))
                st, err = "ok", None
            except Exception as ex:                     # noqa: BLE001
                m, st, err = {}, "error", repr(ex)
            oor = None if m.get("oor_frac") is None else m["oor_frac"] > 0.01
            recs.append(dict(
                exp="ES5", task=task, param=par, arch=arch, init=init, seed=None, mode="a",
                budget=None, replicate_kind="none", n1=8, n2=None if arch == "A1" else 8,
                **m, oor=oor, loss_final=None, n_step_calls=0, t_sec=time.time() - ts,
                t_kind="wall_clock", status=st, error=err,
                interval2=None if arch == "A1" else [lo2, hi2], split_err=split,
                alpha=pb.alpha, sup_raw=pb.sup_raw, beta_h=bh))
            r = recs[-1]
            print(f"{task} {par:<5} {arch:8s} {st:5s} E={r.get('E', float('nan')):.3e} "
                  f"Einf={r.get('E_inf', float('nan')):.3e} Edx={r.get('E_dx', float('nan')):.3e} "
                  f"Edy={r.get('E_dy', float('nan')):.3e} np={r.get('n_params')} "
                  f"oor={r.get('oor_frac')} I2=[{lo2:.3f},{hi2:.3f}] split={split:.1e} "
                  f"bh={bh:.4f} alpha={[round(a, 6) for a in pb.alpha]} {err or ''}", flush=True)
    st = stamp(FILES)
    st.update(torch_num_threads=torch.get_num_threads(), stochastic=False, noise_floor=1e-13,
              n_tr=N_TR, seed_data=SEED_DATA, n_test=f"{N_TEST}x{N_TEST}",
              intervals_quadratic=M.N1, coeffs_per_edge=8, margin2=M.MARGIN,
              note="deterministic variants only; no training")
    OUT.write_text(json.dumps({"stamp": st, "records": recs}, indent=1, ensure_ascii=False))
    rc = stamp([str(OUT)], RAW / "ES5-deterministic.stamp.json")
    print(f"records={len(recs)} errors={sum(r['status'] != 'ok' for r in recs)} "
          f"t_total={time.time() - t0:.1f}s stamp_rc={rc}")


if __name__ == "__main__":
    main()
