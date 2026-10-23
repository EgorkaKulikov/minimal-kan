"""EC3 I/O and second-layer metric (size split of ec3_common / run_ec3; plan EC-p3, -p5 v4):
ES5 data, atomic JSON write, provenance files, D_2, calibration (i)."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json
import sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ec3_common as C                                   # noqa: E402
from es5_problems import N_TR, SEED_DATA, N_TEST, DT     # noqa: E402

FILES = ([str(HERE / f) for f in ("ec3_common.py", "ec3_io.py", "ec3_nets.py", "run_ec3.py",
                                  "es5_models.py", "es5_train.py", "es5_problems.py")]
         + sorted(str(p) for p in (_P.SRC / "kan2").glob("*.py")))


def data():
    """ES5 training points (seed 12345, N_TR=2000) and the 101x101 test grid on DOM."""
    r = torch.rand(N_TR, 2, generator=torch.Generator().manual_seed(SEED_DATA), dtype=DT)
    lo, hi = (torch.tensor([d[i] for d in C.DOM], dtype=DT) for i in (0, 1))
    s = [torch.linspace(a, b, N_TEST, dtype=DT) for a, b in C.DOM]
    return lo + (hi - lo) * r, torch.stack(torch.meshgrid(*s, indexing="ij"), -1).reshape(-1, 2)


def write(out, doc):
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(out)


@torch.no_grad()
def D2(net, w, tg, s_star, Xte):
    """min over second-layer edges of d_aff to h_S on the node range (test grid image).
    A: node ~ al(f+g)+be (LSQ), u=(z-be)/al, span{1,h(u)}: sepE e^{-u}; comp sin u, cos u
    (= a sin(u+c)+b, search over c); add u. Q, P: span{1, z, z^2}."""
    Z = net.core[0](Xte * net.s + net.o).numpy()
    S = next(s for s in C.structures(tg, w) if s[0] == s_star)
    sfg = (C.F(Xte[:, 0]) + C.G(Xte[:, 1])).numpy()
    best = None
    for q in range(w):
        z = np.linspace(Z[:, q].min(), Z[:, q].max(), C.NPT)
        psi = C.edge(net.core[1], 0, q, torch.from_numpy(z))
        if S[2] == "sq":
            cols = [z, z * z]
        else:
            A = np.column_stack([sfg, np.ones_like(sfg)])
            (al, be), *_ = np.linalg.lstsq(A, Z[:, q], rcond=None)
            if abs(al) < 1e-8:
                continue
            u = (z - be) / al
            with np.errstate(over="ignore"):
                cols = {"sepE": [np.exp(-u)], "comp": [np.sin(u), np.cos(u)]}.get(tg, [u])
        d = C.dist(psi, cols)
        if d is not None:
            best = d if best is None else min(best, d)
    return best


def calib_synth():
    """(i) code check: max D over a c + b of exact components (P: 1.7 sin f - 1.2 cos f + 0.3)."""
    m = 0.0
    for tg in ("add", "sep", "sepE", "comp"):
        for w in (1, 2, 4):
            for _, comp, _ in C.structures(tg, w):
                for p, cs in comp.items():
                    t = C.pts(p)
                    cols = [c(t).numpy() for c in cs]
                    y = 0.3 + sum(k * c for k, c in zip((1.7, -1.2), cols))
                    m = max(m, C.dist(y, cols))
    return m
