"""Timing of protocol T-ML-12c-p3 (load-robust amendment of p2): accuracy per compute.

Usage: python time12c.py [--stub] [--modes 1:f64,4:f64,1:f32,4:f32] [--reps 30] [--out DIR]
                         [--max-blocks N] [--warm 120] [--no-noise-check]
Blocks come from plan12c.plan_p3 (p3, L1): a CELL block holds phi_hat and every rival of one (target, eps)
cell at their own K; a CURVE block holds all methods at one (K, d_in) (t(K) curves, crossover K*, p2 M6).
Inside a block the layers are interleaved round-robin over 3 warm-up + reps repetitions in an order fixed
by a seeded shuffle, so they see the same machine load (p2 B1). Statistic (p3, L2): per-layer MINIMUM of
perf_counter over the repetitions (10 % quantile, median, IQR and process_time are descriptive).
Noise rule (p3, L3): load1 is sampled before the block, after every round and after the block; the block
is noisy if max - min of these samples > DELTA_L (relative stability, no absolute level). A noisy block is
retried after PAUSE_RETRY s up to MAX_TRIES times; blocks still noisy go to the end of the mode's queue
and get MAX_TRIES more attempts; then they are written with valid = False, noisy = True. Every attempt
is written. Mode warm-up (p3, L4): WARM s of continuous timing of the first block, not recorded.
"""
import argparse, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

DELTA_L = 1.0          # p3 L3: one fully busy core
PAUSE_RETRY = 20.0     # p3 L3: pause before a repeated attempt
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


def noisy_block(samples, delta=DELTA_L):
    """p3 L3: a block is noisy iff the range of load1 samples taken during it exceeds delta."""
    return (max(samples) - min(samples)) > delta


def time_block(layers, x, reps, seed, samples=None, sampler=None):
    """layers: {name: module}; returns {name: dict of lists} with fwd/fb wall and cpu times.

    If `samples` is a list, sampler() (default load1) is appended after every measured round.
    """
    import torch
    sampler = sampler or load1
    names = sorted(layers)
    random.Random(seed).shuffle(names)
    res = {n: {"fwd": [], "fb": [], "fwd_cpu": [], "fb_cpu": []} for n in names}
    for r in range(reps + WARMUP):
        for n in names:
            lay = layers[n]
            t0, c0 = time.perf_counter(), time.process_time()
            with torch.no_grad():
                lay(x)
            t1, c1 = time.perf_counter(), time.process_time()
            lay.zero_grad(set_to_none=True)
            xg = x.detach().requires_grad_(True)
            (lay(xg) ** 2).mean().backward()
            t2, c2 = time.perf_counter(), time.process_time()
            if r >= WARMUP:
                res[n]["fwd"].append(t1 - t0); res[n]["fb"].append(t2 - t1)
                res[n]["fwd_cpu"].append(c1 - c0); res[n]["fb_cpu"].append(c2 - c1)
        if samples is not None and r >= WARMUP:
            samples.append(sampler())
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


def measure(blk, bi, attempt, rnd, dt, reps, sampler=None):
    """One attempt of a block -> (res, samples, noisy). Seed of the order: 1000*block + attempt (+ round)."""
    sampler = sampler or load1
    layers, x = build(blk, dt)
    samples = [sampler()]
    res = time_block(layers, x, reps, seed=1000 * bi + attempt + 100000 * (rnd - 1),
                     samples=samples, sampler=sampler)
    samples.append(sampler())
    return res, samples, noisy_block(samples)


def run_mode(blocks, attempt_fn, write_fn, sleep=time.sleep, check=True):
    """p3 L3 schedule: up to MAX_TRIES attempts per block (pause before repeats); blocks still noisy are
    re-queued at the end of the mode for MAX_TRIES more attempts (round 2); every attempt is written.
    attempt_fn(bi, blk, attempt, rnd) -> (res, samples, noisy); write_fn(bi, blk, attempt, rnd, res,
    samples, noisy, valid, final). Returns {'attempts', 'noisy_attempts', 'noisy_blocks'}."""
    st = {"attempts": 0, "noisy_attempts": 0, "noisy_blocks": 0}
    queue = list(enumerate(blocks))
    for rnd in (1, 2):
        deferred = []
        for bi, blk in queue:
            for attempt in range(1, MAX_TRIES + 1):
                if attempt > 1:
                    sleep(PAUSE_RETRY)
                res, samples, noisy = attempt_fn(bi, blk, attempt, rnd)
                noisy = bool(noisy) and check
                st["attempts"] += 1; st["noisy_attempts"] += int(noisy)
                last = (not noisy) or (attempt == MAX_TRIES and rnd == 2)
                write_fn(bi, blk, attempt, rnd, res, samples, noisy, check and not noisy, last)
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


def warm_mode(blk, dt, seconds):
    """p3 L4: continuous timing of the first block for `seconds` s, nothing recorded."""
    if seconds <= 0:
        return
    layers, x = build(blk, dt)
    t_end = time.time() + seconds
    while time.time() < t_end:
        time_block(layers, x, 1, seed=0)


def record(blk, bi, m, fam, shape, K, r, th, prec, stub, attempt, rnd, samples, noisy, valid, final):
    import compute12c as CC
    rec = {"protocol": "p3", "kind": blk["kind"], "target": blk["target"], "eps": blk["eps"],
           "block": bi, "method": m, "family": fam, "shape": shape, "K": K, "d_in": blk["d_in"],
           "threads": th, "prec": prec, "stub": stub, "attempt": attempt, "round": rnd,
           "valid": bool(valid), "noisy": bool(noisy), "final": bool(final),
           "load": {"before": samples[0], "after": samples[-1], "range": max(samples) - min(samples),
                    "samples": samples}}
    for v in ("fwd", "fb", "fwd_cpu", "fb_cpu"):
        rec[v + "_min"] = min(r[v])
        rec[v + "_q10"] = q(r[v], .1)
        rec[v + "_med"] = q(r[v], .5)
        rec[v + "_iqr"] = [q(r[v], .25), q(r[v], .75)]
    rec["ops"] = CC.ops_per_input(m, K, fam or "T")
    rec["mem"] = CC.memory_per_input(m, K, 8 if prec == "f64" else 4, fam or "T")
    return rec


def main():
    import torch
    from plan12c import plan_p3
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--modes", default="1:f64")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "raw"))
    ap.add_argument("--max-blocks", type=int, default=0, help="first N blocks only (smoke)")
    ap.add_argument("--warm", type=float, default=WARM)
    ap.add_argument("--no-noise-check", action="store_true")
    a = ap.parse_args()
    blocks = plan_p3(a.stub)
    if a.max_blocks:
        blocks = blocks[:a.max_blocks]
    os.makedirs(a.out, exist_ok=True)
    out = open(os.path.join(a.out, "time12c-stub.jsonl" if a.stub else "time12c.jsonl"), "a")
    summary = {}
    for mode in a.modes.split(","):
        th, prec = mode.split(":")
        th = int(th)
        torch.set_num_threads(th)
        dt = torch.float64 if prec == "f64" else torch.float32
        warm_mode(blocks[0], dt, a.warm)

        def attempt_fn(bi, blk, attempt, rnd):
            return measure(blk, bi, attempt, rnd, dt, a.reps)

        def write_fn(bi, blk, attempt, rnd, res, samples, noisy, valid, final):
            for key, r in res.items():
                m, fam, shape, K = json.loads(key)
                out.write(json.dumps(record(blk, bi, m, fam, shape, K, r, th, prec, a.stub, attempt, rnd,
                                            samples, noisy, valid, final)) + "\n")
            out.flush()
            print(f"block {bi + 1}/{len(blocks)} {blk['kind']} {blk['target'] or ''} eps={blk['eps']} "
                  f"K={blk['K']} d={blk['d_in']} {mode} try={attempt} round={rnd} noisy={noisy} "
                  f"load={samples[0]:.2f}->{samples[-1]:.2f} range={max(samples) - min(samples):.2f}",
                  flush=True)

        summary[mode] = run_mode(blocks, attempt_fn, write_fn, check=not a.no_noise_check)
        s = summary[mode]
        print(f"MODE {mode} blocks={len(blocks)} attempts={s['attempts']} noisy_attempts="
              f"{s['noisy_attempts']} noisy_blocks={s['noisy_blocks']}", flush=True)
    json.dump(summary, open(os.path.join(a.out, "time12c-summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
