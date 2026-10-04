# -*- coding: utf-8 -*-
"""EX draft probe (role 13; plan experiment-plan-EX*.md, NOT frozen; outside hypothesis cells).
(a) EC1-RBF: Gaussian RBF, w=c*h, c chosen on a validation grid; probe targets f2:0.03, ET:0.7,4, EP:1.5,5.
(c) EC3y: calibration of extended exact families for sepE, comp on EC3 components f=sin2x, g=exp(-4t).
Run from repo root: python3 experiments/scripts/kan2/ex_probe.py"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import sys, math, time
from pathlib import Path
import numpy as np
K2 = _P.REPO
sys.path[:0] = [str(_P.SCRIPTS), str(_P.SRC)]
OUT = _P.RAW / "probe/EX-probe.txt"
L = []; P = L.append; T0 = time.time()
LEV = sorted({int(4 * 64 ** (k / 15) + 1e-9) for k in range(16)})
CG = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
TAU = [1e-2, 1e-4, 1e-6, 1e-8]

def ev(fn, t):
    try:
        y = fn(t)
    except Exception:
        import torch
        y = fn(torch.as_tensor(t, dtype=torch.float64))
    if hasattr(y, "detach"):
        y = y.detach().numpy()
    return np.asarray(y, float).ravel()

def G(t, m, a, b, c):
    ce = np.linspace(a, b, m); w = c * (b - a) / (m - 1)
    return np.exp(-((t[:, None] - ce[None, :]) / w) ** 2)

def ntol(Ns, Es, tau):
    ok = [e <= tau for e in Es]
    for i in range(len(Ns)):
        if all(ok[i:]):
            return Ns[i]
    return None

def mind(u, v):
    v = np.sort(v); i = np.clip(np.searchsorted(v, u), 1, len(v) - 1)
    return float(np.minimum(abs(u - v[i - 1]), abs(u - v[i])).min())

P("# EX probe (draft, outside hypothesis cells). (a) RBF-w; E = rel. discrete L2 on EC1 test grid (probe only)")
P(f"levels {LEV}; c grid {CG}; rcond 1e-13; N_par = m+1; row N:c*,E,rank/m,log10 cond")
try:
    import ec1_common as EC
    for s in ("f2:0.03", "ET:0.7,4", "EP:1.5,5"):
        T = EC.target(s); a, b = T["a"], T["b"]
        tf, tt = EC.grids_for(T)
        tv = np.unique(np.concatenate([a + (np.arange(1000) + 1 / 3) * (b - a) / 1000] +
                                      [l + (np.arange(500) + 1 / 3) * (r - l) / 500 for l, r in T["layers"]]))
        dv = min(mind(tv, tf), mind(tv, tt)); assert dv > 1e-12, dv
        yf, yv, yt = ev(T["f"], tf), ev(T["f"], tv), ev(T["f"], tt)
        Ns, Ev, E1, Eo, rows = [], [], [], [], []
        for N in LEV:
            m = N - 1
            if m < 3:
                continue
            recs = []
            for c in CG:
                co, _, rk, sv = np.linalg.lstsq(G(tf, m, a, b, c), yf, rcond=1e-13)
                evl = np.linalg.norm(G(tv, m, a, b, c) @ co - yv) / np.linalg.norm(yv)
                et = np.linalg.norm(G(tt, m, a, b, c) @ co - yt) / np.linalg.norm(yt)
                recs.append((evl, c, et, rk, sv[0] / max(sv[-1], 1e-300)))
            emin = min(r[0] for r in recs)
            sel = min((r for r in recs if r[0] <= emin * (1 + 1e-3)), key=lambda r: r[1])
            Ns.append(N); Ev.append(sel[2]); E1.append([r[2] for r in recs if r[1] == 1.0][0])
            Eo.append(min(r[2] for r in recs))
            rows.append(f"{N}:c{sel[1]:g},{sel[2]:.1e},{sel[3]}/{m},{math.log10(sel[4]):.0f}")
        P(f"## {s}: val-grid min dist {dv:.1e}")
        for i in range(0, len(rows), 5):
            P("  " + "  ".join(rows[i:i + 5]))
        P("  Ntol strict (RBF-w | c=1 | test-oracle c): " + "; ".join(
            f"{t:g}: {ntol(Ns, Ev, t)}|{ntol(Ns, E1, t)}|{ntol(Ns, Eo, t)}" for t in TAU))
        P(f"  levels with E(c*) > 2 E(test-oracle c): {sum(e > 2 * o for e, o in zip(Ev, Eo))}/{len(Ns)}")
except Exception as ex:
    P(f"(a) FAILED: {type(ex).__name__}: {ex}")

P("# (c) EC3y calibration: d = rel. LSQ distance to span{1,cols} (EC3 d), 2001 points")
x = np.linspace(0, math.pi, 2001); t = np.linspace(0, 1, 2001)
def d(phi, cols):
    phi = np.asarray(phi, float); den = np.linalg.norm(phi - phi.mean())
    A = np.column_stack([np.ones_like(phi)] + list(cols))
    c = np.linalg.lstsq(A, phi, rcond=None)[0]
    return float(np.linalg.norm(phi - A @ c) / den)
FX = {"A": lambda f: [f], "Q": lambda f: [np.exp(-f)], "Qext": lambda f: [np.exp(-f), np.exp(f)],
      "P": lambda f: [np.sin(f), np.cos(f)], "Pext": lambda f: [np.sin(f), np.cos(f), 1 / np.cos(f)]}
FT = {"A": lambda g: [g], "Q": lambda g: [np.exp(-g)], "Qext": lambda g: [np.exp(-g), np.exp(g)],
      "P": lambda g: [np.sin(g), np.cos(g)], "Pext": lambda g: [np.sin(g), np.cos(g), 1 / np.sin(g), 1 / np.cos(g)]}
fx = lambda s: np.sin(2 * (1 + s) * x); gt = lambda s: np.exp(-4 * (1 + s) * t)
AX = {"x": x, "x2": x ** 2, "cosx": np.cos(x), "sin4x": np.sin(4 * x), "cos2x": np.cos(2 * x)}
AT = {"t": t, "t2": t ** 2, "sinpit": np.sin(np.pi * t), "cospit": np.cos(np.pi * t),
      "1/(1+t)": 1 / (1 + t), "e-2t": np.exp(-2 * t)}
NEAR = {"x": {"f^2": fx(0) ** 2, "f^3": fx(0) ** 3}, "t": {"g^2": gt(0) ** 2, "sqrt g": np.sqrt(gt(0))}}
rng = np.random.default_rng(0)
for fam in FX:
    for inp, F, comp, AL in (("x", FX[fam], fx, AX), ("t", FT[fam], gt, AT)):
        B = F(comp(0))
        ex_ = max(d(rng.normal() + sum(rng.normal() * c for c in B), B) for _ in range(5))
        al = {k: d(v, B) for k, v in AL.items()}
        det = min(d(c, B) for s in (-0.1, 0.1) for c in F(comp(s)))
        P(f"{fam:4s} {inp}: exact {ex_:.0e}; alien min {min(al.values()):.3f} ({min(al, key=al.get)}) "
          f"max {max(al.values()):.3f}; detune min {det:.1e}; near " +
          ", ".join(f"{k} {d(v, B):.1e}" for k, v in NEAR[inp].items()))
for f1, f2_ in (("A", "Qext"), ("Qext", "A"), ("A", "Pext"), ("Pext", "A")):
    P(f"cross {f1}->{f2_}: x {min(d(c, FX[f2_](fx(0))) for c in FX[f1](fx(0))):.2e}; "
      f"t {min(d(c, FT[f2_](gt(0))) for c in FT[f1](gt(0))):.2e}")
P(f"TIME {time.time() - T0:.1f} s")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
