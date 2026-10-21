"""Timing of protocol T-ML-12c-p1 (accuracy per compute). Quiet queue, interleaved methods.

Usage: python time12c.py [--stub] [--modes 1:f64,4:f64,1:f32,4:f32] [--reps 30] [--no-quiet-check]
P_eps is read from ../T-ML-12/raw/L/full-analysis.json (node of the median over 10 seeds);
--stub reads pilot-analysis.json and labels every record 'stub' (code check only, never for the paper).
"""
import argparse, json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))


def needed_nodes(path):
    """{(dim, method): set(K)} for all cells with a finite node."""
    res = json.load(open(path))
    need = {}
    for key, c in res["cells"].items():
        _, t, m, eps = key.split("|")
        med = c.get("median", math.inf)
        if med is None or not math.isfinite(med):
            continue
        dim = 2 if t.startswith(("a", "add")) else 1
        node = c.get("node")
        if node is None:            # analyses before r11 have no 'node': next grid node >= median
            from grant_bench.modeL12 import node_at_or_above
            node = node_at_or_above(med, dim)
        if node is not None:
            need.setdefault((dim, m), set()).add(int(node))
    return need


def make(method, K, d_in, dtype):
    import torch
    from minimal_spline_basis import BasisConfig
    from grant_bench import edges_own as eo
    from grant_bench.ms_fused import MSFusedLayer
    from grant_bench.sparse_bspline import SparseBSplineLayer
    if method == "phi_hat":       # family does not change the cost class; T as declared (sec. 2)
        lay = MSFusedLayer(d_in, 1, BasisConfig("T", n=max(3, K - 2), gamma=3.0))
    elif method == "B":
        lay = MSFusedLayer(d_in, 1, BasisConfig("B", n=max(3, K - 2)))
    elif method == "bspl3":
        lay = SparseBSplineLayer(d_in, 1, max(1, K - 3), 3)
    elif method == "cheb":
        lay = eo.ChebLayer(d_in, 1, max(1, K - 1), 1.0, True, 1.0)
    elif method in ("fourier", "fourier_per"):
        lay = eo.FourierLayer(d_in, 1, max(1, (K - 1) // 2), math.pi, False)
    elif method == "rbf":
        lay = eo.RBFLayer(d_in, 1, max(2, K), 1.0, (-1.0, 1.0), False, layernorm=False)
    else:
        raise ValueError(method)
    return lay.to(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--modes", default="1:f64")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--max-K", type=int, default=10 ** 9)
    ap.add_argument("--no-quiet-check", action="store_true")
    a = ap.parse_args()
    src = os.path.join(HERE, "..", "T-ML-12", "raw", "L", "pilot-analysis.json" if a.stub else "full-analysis.json")
    if not os.path.exists(src):
        sys.exit(f"no {src}: run T-ML-12 L full first (or --stub)")
    need = needed_nodes(src)
    out = open(os.path.join(HERE, "raw", "time12c-stub.jsonl" if a.stub else "time12c.jsonl"), "a")
    for mode in a.modes.split(","):
        th, prec = mode.split(":")
        os.environ["OMP_NUM_THREADS"] = th
        import torch
        torch.set_num_threads(int(th))
        dt = torch.float64 if prec == "f64" else torch.float32
        for (d_in, m), Ks in sorted(need.items()):
            for K in sorted(k for k in Ks if k <= a.max_K):
                load0 = os.getloadavg()[0]
                if not a.no_quiet_check and load0 > 1.5:
                    print("noisy", load0); continue
                torch.manual_seed(0)
                x = (2 * torch.rand(4096, d_in, dtype=dt) - 1).requires_grad_(True)
                lay = make(m, K, d_in, dt)
                tf, tb = [], []
                for r in range(a.reps + 3):
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        lay(x)
                    t1 = time.perf_counter()
                    lay.zero_grad(); x.grad = None
                    (lay(x) ** 2).mean().backward()
                    t2 = time.perf_counter()
                    if r >= 3:
                        tf.append(t1 - t0); tb.append(t2 - t1)
                tf.sort(); tb.sort(); q = lambda v, f: v[int(f * (len(v) - 1))]
                rec = {"method": m, "K": K, "d_in": d_in, "threads": int(th), "prec": prec,
                       "fwd_med": q(tf, .5), "fwd_iqr": [q(tf, .25), q(tf, .75)],
                       "fb_med": q(tb, .5), "fb_iqr": [q(tb, .25), q(tb, .75)],
                       "load": [load0, os.getloadavg()[0]], "stub": a.stub,
                       "valid": (not a.no_quiet_check) and load0 <= 1.5 and os.getloadavg()[0] <= 1.5}
                out.write(json.dumps(rec) + "\n"); out.flush()
                print(m, K, d_in, mode, f"{rec['fwd_med']*1e3:.2f} / {rec['fb_med']*1e3:.2f} ms")


if __name__ == "__main__":
    main()
