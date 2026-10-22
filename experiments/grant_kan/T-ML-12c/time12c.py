"""Timing of protocol T-ML-12c-p4 (p3 load-robust amendment + p4 fixes): accuracy per compute.

Usage: python time12c.py [--stub] [--modes 1:f64,4:f64,1:f32,4:f32] [--reps 30] [--out DIR]
                         [--max-blocks N] [--blocks I,J,...] [--warm 120] [--t0 0.1] [--no-noise-check]
Blocks come from plan12c.plan_p3 (p3, L1): a CELL block holds phi_hat and every rival of one (target, eps)
cell at their own K; a CURVE block holds all methods at one (K, d_in) (t(K) curves, crossover K*, p2 M6).
p4 M1 (equal sample duration): one timing sample of a layer part (forward / forward+backward) is n
consecutive calls timed together, n = ceil(T0 / t_cal), t_cal = minimum of NCAL calibration calls, so
every sample lasts >= T0 and layers whose calls differ 10x in duration get the same exposure to the
machine's noise; the stored value is time per call. Layers are interleaved round-robin over WARMUP + reps
rounds; the layer order is reshuffled in every round (seed 100 * block_seed + round, p4 m4).
Statistic (p3, L2): per-layer MINIMUM of perf_counter; the process_time minimum and the wall median are
written for the declared sensitivity check (p4 M1); q10 and IQR are descriptive.
Noise rule (p3 L3 + p4 M2): a block is noisy if the range of load1 samples (before, after every round,
after) exceeds DELTA_L, or, in 1-thread modes, if the CPU/wall ratio rho of the timing process over the
measured rounds is below RHO_MIN. A noisy block is retried up to MAX_TRIES times after PAUSE_RETRY s of
untimed computation of the same block (keeps the process's own share of load1, p4 m5); blocks still
noisy go to the end of the mode's queue for MAX_TRIES more attempts; then they are written with
valid = False, noisy = True. Every attempt is written. Mode warm-up (p3, L4): WARM s, not recorded.
--blocks I,J re-times only the listed plan blocks (author's decision after the noise gate, p4 M3);
its records carry rerun = True and the summary goes to time12c-summary-rerun.json.
"""
import argparse, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

PROTOCOL = "p4"
DELTA_L = 1.0          # p3 L3: range of load1 inside a block
RHO_MIN = 0.90         # p4 M2: CPU/wall of the timing process over a block, 1-thread modes
T0 = 0.1               # p4 M1: minimal duration of one timing sample, s (declared before the run)
NCAL = 3               # p4 M1: calibration calls per layer part
PAUSE_RETRY = 20.0     # p3 L3: pause before a repeated attempt (p4 m5: untimed computation)
MAX_TRIES = 3
WARMUP = 3
WARM = 120.0           # p3 L4: mode warm-up, s
BATCH = 4096
LOAD_MARGIN = 1.5      # p2 B2 rule, kept only for the record (quiet())


def load1():
    return os.getloadavg()[0]


def quiet(threads):
    """p2 B2 level rule (superseded by p3 L3; kept for p2 records/tests)."""
    l1, l5, _ = os.getloadavg()
    return (l1 - threads) <= LOAD_MARGIN, l1, l5


def noisy_block(samples, delta=DELTA_L, rho=None, rho_min=None):
    """p3 L3 + p4 M2: noisy iff the load1 range exceeds delta, or rho < rho_min (rho_min None: no check)."""
    if (max(samples) - min(samples)) > delta:
        return True
    return rho_min is not None and rho is not None and rho < rho_min


def n_calls(t_cal, t0=T0):
    """p4 M1: consecutive calls per sample so that one sample lasts >= t0 (at least 1)."""
    if t0 <= 0:
        return 1
    return max(1, int(math.ceil(t0 / max(t_cal, 1e-9))))


def interleave(fns, reps, seed, t0=T0, warmup=WARMUP, clock=time.perf_counter, cpu=time.process_time,
               on_round=None):
    """p4 M1/m4. fns = {name: {"fwd": f, "fb": g}} (zero-argument callables).

    Calibration: NCAL calls of each part, n = n_calls(min call time, t0). One sample = n consecutive calls
    timed together, stored per call. warmup + reps rounds; the layer order of round r is a shuffle with
    Random(100 * seed + r). on_round() is called after every measured round.
    Returns (res, info): res[name] = {"fwd", "fb", "fwd_cpu", "fb_cpu": per-call times of the measured
    rounds}; info = {"n": {name: {"fwd": n, "fb": n}}, "wall", "cpu" (totals of measured samples),
    "rho" = cpu / wall, "t0"}.
    """
    names = sorted(fns)
    n = {}
    for nm in names:
        n[nm] = {}
        for part in ("fwd", "fb"):
            ts = []
            for _ in range(NCAL):
                a = clock()
                fns[nm][part]()
                ts.append(clock() - a)
            n[nm][part] = n_calls(min(ts), t0)
    res = {nm: {"fwd": [], "fb": [], "fwd_cpu": [], "fb_cpu": []} for nm in names}
    wall = cput = 0.0
    for r in range(warmup + reps):
        order = list(names)
        random.Random(100 * seed + r).shuffle(order)
        for nm in order:
            for part in ("fwd", "fb"):
                f, k = fns[nm][part], n[nm][part]
                w0, c0 = clock(), cpu()
                for _ in range(k):
                    f()
                w1, c1 = clock(), cpu()
                if r >= warmup:
                    res[nm][part].append((w1 - w0) / k)
                    res[nm][part + "_cpu"].append((c1 - c0) / k)
                    wall += w1 - w0
                    cput += c1 - c0
        if r >= warmup and on_round is not None:
            on_round()
    return res, {"n": n, "wall": wall, "cpu": cput, "rho": (cput / wall if wall > 0 else None), "t0": t0}


def time_block(layers, x, reps, seed, samples=None, sampler=None, t0=T0, info=None):
    """layers: {name: module}; returns {name: dict of lists} of per-call fwd/fb wall and cpu times.

    If `samples` is a list, sampler() (default load1) is appended after every measured round; if `info`
    is a dict, it receives the interleave info (n per layer part, rho, t0).
    """
    import torch
    sampler = sampler or load1

    def fwd(lay):
        def f():
            with torch.no_grad():
                lay(x)
        return f

    def fb(lay):
        def g():
            lay.zero_grad(set_to_none=True)
            xg = x.detach().requires_grad_(True)
            (lay(xg) ** 2).mean().backward()
        return g

    fns = {nm: {"fwd": fwd(lay), "fb": fb(lay)} for nm, lay in layers.items()}
    on_round = (lambda: samples.append(sampler())) if samples is not None else None
    res, inf = interleave(fns, reps, seed, t0=t0, on_round=on_round)
    if info is not None:
        info.update(inf)
    return res


def q(v, f):
    v = sorted(v)
    return v[int(round(f * (len(v) - 1)))]


def lkey(m, fam, shape, K):
    return json.dumps([m, fam, shape, K], sort_keys=True)


def build(blk, dt):
    import torch
    import compute12c as CC
    torch.manual_seed(0)
    x = 2 * torch.rand(BATCH, blk["d_in"], dtype=dt) - 1
    layers = {}
    for m, fam, shape, K in blk["layers"]:
        torch.manual_seed(0)
        layers[lkey(m, fam, shape, K)] = CC.make(m, K, blk["d_in"], dt, fam, shape)
    return layers, x


def measure(blk, bi, attempt, rnd, dt, reps, sampler=None, threads=None, t0=T0):
    """One attempt of a block -> (res, samples, noisy, info). Order seed: 1000*block + attempt +
    100000*(round - 1), reshuffled every repetition (p4 m4). threads == 1 enables the CPU/wall check (M2)."""
    sampler = sampler or load1
    layers, x = build(blk, dt)
    samples = [sampler()]
    info = {}
    res = time_block(layers, x, reps, seed=1000 * bi + attempt + 100000 * (rnd - 1),
                     samples=samples, sampler=sampler, t0=t0, info=info)
    samples.append(sampler())
    info["rho_min"] = RHO_MIN if threads == 1 else None
    return res, samples, noisy_block(samples, rho=info.get("rho"), rho_min=info["rho_min"]), info


def run_mode(blocks, attempt_fn, write_fn, sleep=time.sleep, check=True, ids=None, pause=None):
    """p3 L3 schedule: up to MAX_TRIES attempts per block (pause before repeats); blocks still noisy are
    re-queued at the end of the mode for MAX_TRIES more attempts (round 2); every attempt is written.
    attempt_fn(bi, blk, attempt, rnd) -> (res, samples, noisy[, info]); write_fn(bi, blk, attempt, rnd, res,
    samples, noisy, valid, final[, info=...]). ids: plan indices of `blocks` (default 0..n-1).
    pause(blk, s), if given, replaces sleep(s) before a repeated attempt (p4 m5).
    Returns {'attempts', 'noisy_attempts', 'noisy_blocks'}."""
    st = {"attempts": 0, "noisy_attempts": 0, "noisy_blocks": 0}
    queue = list(zip(ids if ids is not None else range(len(blocks)), blocks))
    for rnd in (1, 2):
        deferred = []
        for bi, blk in queue:
            for attempt in range(1, MAX_TRIES + 1):
                if attempt > 1:
                    if pause is not None:
                        pause(blk, PAUSE_RETRY)
                    else:
                        sleep(PAUSE_RETRY)
                out = attempt_fn(bi, blk, attempt, rnd)
                res, samples, noisy = out[:3]
                extra = {"info": out[3]} if len(out) > 3 else {}
                noisy = bool(noisy) and check
                st["attempts"] += 1; st["noisy_attempts"] += int(noisy)
                last = (not noisy) or (attempt == MAX_TRIES and rnd == 2)
                write_fn(bi, blk, attempt, rnd, res, samples, noisy, check and not noisy, last, **extra)
                if not noisy:
                    break
            else:
                if rnd == 1:
                    deferred.append((bi, blk))
                else:
                    st["noisy_blocks"] += 1
        queue = deferred
        if not queue:
            break
    return st


def warm_mode(blk, dt, seconds, t0=T0):
    """p3 L4 (and p4 m5 retry pause): continuous timing of `blk` for `seconds` s, nothing recorded."""
    if seconds <= 0:
        return
    layers, x = build(blk, dt)
    t_end = time.time() + seconds
    while time.time() < t_end:
        time_block(layers, x, 1, seed=0, t0=t0)


def record(blk, bi, m, fam, shape, K, r, th, prec, stub, attempt, rnd, samples, noisy, valid, final,
           info=None, rerun=False):
    import compute12c as CC
    info = info or {}
    key = lkey(m, fam, shape, K)
    n = info.get("n", {}).get(key, {})
    rec = {"protocol": PROTOCOL, "kind": blk["kind"], "target": blk["target"], "eps": blk["eps"],
           "block": bi, "method": m, "family": fam, "shape": shape, "K": K, "d_in": blk["d_in"],
           "roles": blk.get("roles", {}).get(key, []),
           "threads": th, "prec": prec, "stub": stub, "attempt": attempt, "round": rnd, "rerun": bool(rerun),
           "valid": bool(valid), "noisy": bool(noisy), "final": bool(final),
           "load": {"before": samples[0], "after": samples[-1], "range": max(samples) - min(samples),
                    "samples": samples},
           "cpu_wall": {"rho": info.get("rho"), "rho_min": info.get("rho_min")},
           "t0": info.get("t0"), "n_fwd": n.get("fwd"), "n_fb": n.get("fb")}
    for v in ("fwd", "fb", "fwd_cpu", "fb_cpu"):
        rec[v + "_min"] = min(r[v])
        rec[v + "_q10"] = q(r[v], .1)
        rec[v + "_med"] = q(r[v], .5)
        rec[v + "_iqr"] = [q(r[v], .25), q(r[v], .75)]
    rec["ops"] = CC.ops_per_input(m, K, fam or "T")
    rec["mem"] = CC.memory_per_input(m, K, 8 if prec == "f64" else 4, fam or "T")
    return rec


def is_class_c_cell(blk):
    return blk["kind"] == "cell" and (blk["target"] or "").startswith("c_")


def main():
    import torch
    from plan12c import plan_p3
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--modes", default="1:f64")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "raw"))
    ap.add_argument("--max-blocks", type=int, default=0, help="first N blocks only (smoke)")
    ap.add_argument("--blocks", default="", help="comma-separated plan indices (rerun, p4 M3)")
    ap.add_argument("--warm", type=float, default=WARM)
    ap.add_argument("--t0", type=float, default=T0)
    ap.add_argument("--no-noise-check", action="store_true")
    a = ap.parse_args()
    blocks = plan_p3(a.stub)
    ids = list(range(len(blocks)))
    if a.blocks:
        ids = [int(s) for s in a.blocks.split(",")]
    elif a.max_blocks:
        ids = ids[:a.max_blocks]
    sel = [blocks[i] for i in ids]
    os.makedirs(a.out, exist_ok=True)
    out = open(os.path.join(a.out, "time12c-stub.jsonl" if a.stub else "time12c.jsonl"), "a")
    summary = {}
    for mode in a.modes.split(","):
        th, prec = mode.split(":")
        th = int(th)
        torch.set_num_threads(th)
        dt = torch.float64 if prec == "f64" else torch.float32
        warm_mode(sel[0], dt, a.warm, a.t0)
        noisy_final = []

        def attempt_fn(bi, blk, attempt, rnd):
            return measure(blk, bi, attempt, rnd, dt, a.reps, threads=th, t0=a.t0)

        def write_fn(bi, blk, attempt, rnd, res, samples, noisy, valid, final, info=None):
            for key, r in res.items():
                m, fam, shape, K = json.loads(key)
                out.write(json.dumps(record(blk, bi, m, fam, shape, K, r, th, prec, a.stub, attempt, rnd,
                                            samples, noisy, valid, final, info=info,
                                            rerun=bool(a.blocks))) + "\n")
            out.flush()
            if final and noisy:
                noisy_final.append({"block": bi, "kind": blk["kind"], "target": blk["target"],
                                    "eps": blk["eps"], "K": blk["K"], "d_in": blk["d_in"]})
            rho = (info or {}).get("rho")
            print(f"block {bi + 1}/{len(blocks)} {blk['kind']} {blk['target'] or ''} eps={blk['eps']} "
                  f"K={blk['K']} d={blk['d_in']} {mode} try={attempt} round={rnd} noisy={noisy} "
                  f"load={samples[0]:.2f}->{samples[-1]:.2f} range={max(samples) - min(samples):.2f} "
                  f"rho={'NA' if rho is None else format(rho, '.3f')}", flush=True)

        def pause(blk, s):
            warm_mode(blk, dt, s, a.t0)

        s = run_mode(sel, attempt_fn, write_fn, check=not a.no_noise_check, ids=ids, pause=pause)
        s["noisy_final_blocks"] = noisy_final
        s["classC_cell_blocks"] = sum(1 for b in sel if is_class_c_cell(b))
        s["noisy_classC_cell_blocks"] = sum(1 for z in noisy_final if is_class_c_cell(z))
        summary[mode] = s
        print(f"MODE {mode} blocks={len(sel)} attempts={s['attempts']} noisy_attempts="
              f"{s['noisy_attempts']} noisy_blocks={s['noisy_blocks']} noisy_classC_cell_blocks="
              f"{s['noisy_classC_cell_blocks']}/{s['classC_cell_blocks']}", flush=True)
    name = "time12c-summary-rerun.json" if a.blocks else "time12c-summary.json"
    json.dump(summary, open(os.path.join(a.out, name), "w"), indent=1)


if __name__ == "__main__":
    main()
