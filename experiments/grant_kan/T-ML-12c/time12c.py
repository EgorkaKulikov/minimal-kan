"""Timing of protocol T-ML-12c-p2 (accuracy per compute). Quiet queue, interleaved methods, repeats.

Usage: python time12c.py [--stub] [--modes 1:f64,4:f64,1:f32,4:f32] [--reps 30] [--Ks 8,16,...]
P_eps nodes and phi_hat families are read from ../T-ML-12/raw/L/full-analysis.json and full.jsonl
(10 seeds); --stub uses the pilot files and labels every record 'stub' (code check only, never for the
paper). Besides the nodes needed by cells, every method is timed on the whole GRID (t(K) curves and
the crossover K*, p2 M6).

Quiet-queue rule (p2, B2): before each block wait PAUSE s, then require load1 - threads <= 1.5; after
the block require the same. A block failing either check is repeated up to 3 times, then written with
valid = False, noisy = True. load1, load5 and the free margin are written in every record.
Interleaving (p2, B1): a block = one (K, d_in, mode) node with ALL methods of the node; inside a block
the 30 repetitions loop over the methods in an order fixed by a seeded shuffle per block.
"""
import argparse, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

PAUSE = 20.0
LOAD_MARGIN = 1.5
MAX_TRIES = 3
WARMUP = 3


def quiet(threads):
    l1, l5, _ = os.getloadavg()
    return (l1 - threads) <= LOAD_MARGIN, l1, l5


def time_block(layers, x, reps, seed):
    """layers: {name: module}; returns {name: dict of lists} with fwd/fb wall and cpu times."""
    import torch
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
    return res


def q(v, f):
    v = sorted(v)
    return v[int(round(f * (len(v) - 1)))]


def main():
    import torch
    from plan12c import plan
    import compute12c as CC
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--modes", default="1:f64")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--no-quiet-check", action="store_true")
    ap.add_argument("--Ks", default="")
    a = ap.parse_args()
    blocks = plan(a.stub, [int(k) for k in a.Ks.split(",") if k])
    out_path = os.path.join(HERE, "raw", "time12c-stub.jsonl" if a.stub else "time12c.jsonl")
    out = open(out_path, "a")
    for mode in a.modes.split(","):
        th, prec = mode.split(":")
        torch.set_num_threads(int(th))
        dt = torch.float64 if prec == "f64" else torch.float32
        for bi, blk in enumerate(blocks):
            K, d_in = blk["K"], blk["d_in"]
            for attempt in range(1, MAX_TRIES + 1):
                if not a.no_quiet_check:
                    time.sleep(PAUSE)
                ok0, l1a, l5a = quiet(int(th))
                torch.manual_seed(0)
                x = 2 * torch.rand(4096, d_in, dtype=dt) - 1
                layers = {}
                for m, fam, shape in blk["methods"]:
                    torch.manual_seed(0)
                    lay = CC.make(m, K, d_in, dt, fam, shape)
                    layers[f"{m}|{fam or ''}"] = lay
                res = time_block(layers, x, a.reps, seed=1000 * bi + attempt)
                ok1, l1b, l5b = quiet(int(th))
                valid = a.no_quiet_check or (ok0 and ok1)
                if valid or attempt == MAX_TRIES:
                    break
            for key, r in res.items():
                m, fam = key.split("|")
                rec = {"method": m, "family": fam or None, "K": K, "d_in": d_in, "threads": int(th),
                       "prec": prec, "stub": a.stub, "attempt": attempt,
                       "valid": bool(valid) and not a.no_quiet_check, "noisy": not valid,
                       "load": {"before": [l1a, l5a], "after": [l1b, l5b]}}
                for v in ("fwd", "fb", "fwd_cpu", "fb_cpu"):
                    rec[v + "_med"] = q(r[v], .5)
                    rec[v + "_iqr"] = [q(r[v], .25), q(r[v], .75)]
                rec["ops"] = CC.ops_per_input(m, K, fam or "T")
                rec["mem"] = CC.memory_per_input(m, K, 8 if prec == "f64" else 4, fam or "T")
                out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"block {bi + 1}/{len(blocks)} K={K} d={d_in} {mode} valid={valid} "
                  f"load={l1a:.2f}/{l1b:.2f}", flush=True)


if __name__ == "__main__":
    main()
