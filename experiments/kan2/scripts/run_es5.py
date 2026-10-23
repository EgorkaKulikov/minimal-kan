"""ES5 mode (a) training part (plan experiment-plan-ES5*.md §5, §7, §8): configuration x
variant(s) x seeds -> experiments/kan2/raw/ES5-<prob>-<cfg>-<variant>[-s<a>-<b>][-x2].json
(+ .stamp.json). Variants: spec, B, cub, mlp (random init, seeds); spec-i, B-i (S6-a start,
trained once), A1 (direct LSQ); group det = spec-i,B-i,A1.
usage: run_es5.py --prob P1 --cfg 1 --variant spec --seeds 0-9 --budget-mult 1"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import es5_train as T                                      # noqa: E402
import es5_models as M                                     # noqa: E402
from es5_problems import Problem                           # noqa: E402

NAN = float("nan")


def seed_list(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True, choices=["P1", "P2", "P3", "P4"])
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--budget-mult", type=int, default=1, choices=[1, 2])
    ap.add_argument("--out-dir", default=str(T.RAW))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    vs = T.GROUPS.get(a.variant, a.variant).split(",")
    bad = [v for v in vs if v not in T.VARIANTS]
    if bad:
        ap.error(f"unknown variant(s) {bad}")
    seeds = seed_list(a.seeds)
    stoch = any(v not in T.DETERMINISTIC for v in vs)
    par = float(a.cfg) if "." in a.cfg else int(a.cfg)
    pb = Problem(a.prob, par)
    Xtr, Xte = pb.train_points(), pb.test_grid()
    lo2, hi2 = M.interval2(pb, Xtr)
    name = f"ES5-{a.prob}-{a.cfg}-{a.variant.replace(',', '+')}"
    name += (f"-s{a.seeds}" if stoch and a.seeds != "0-9" else "")
    name += (f"-x{a.budget_mult}" if a.budget_mult != 1 else "") + a.tag
    out = Path(a.out_dir) / f"{name}.json"
    cmd = ("perl -e 'alarm shift; exec @ARGV' 480 python3 "
           "experiments/kan2/scripts/run_es5.py " + " ".join(sys.argv[1:]))
    st = T.stamp(cmd, f"{seeds[0]}..{seeds[-1]}" if stoch else "none (deterministic)")
    st.update(T.protocol(a.budget_mult), stochastic=stoch)
    t0, recs = time.time(), []
    for v in vs:
        for s in ([None] if v in T.DETERMINISTIC else seeds):
            r = T.run_one(v, pb, Xtr, Xte, lo2, hi2, s, a.budget_mult)
            recs.append(r)
            print(f"{a.prob} {a.cfg} {v:6s} seed={s} {r['status']} E={r.get('E', NAN):.3e} "
                  f"Einf={r.get('E_inf', NAN):.3e} Edx={r.get('E_dx', NAN):.3e} "
                  f"Edy={r.get('E_dy', NAN):.3e} E0={r['E_init']} oor={r.get('oor_frac')} "
                  f"loss={r['loss_final']} np={r.get('n_params')} calls={r['n_step_calls']} "
                  f"t={r['t_sec']:.1f}s {r['error'] or ''}", flush=True)
            out.write_text(json.dumps({"stamp": st, "records": recs}, indent=1,
                                      ensure_ascii=False))
    rc = T.stamp(cmd, "n/a (stamp of output)", out.with_suffix(".stamp.json"), [str(out)])
    ne = sum(r["status"] != "ok" for r in recs)
    print(f"DONE {name} records={len(recs)} errors={ne} t_total={time.time() - t0:.1f}s "
          f"threads={st['torch_num_threads']} stamp_rc={rc}")
    return 3 if ne else 0


if __name__ == "__main__":
    sys.exit(main())
