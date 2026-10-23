"""ES1/ES3 common: bases, collocation sets, exact solutions, metrics, stamp."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import hashlib, json, math, platform, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = _P.REPO                                       # repository root
from minimal_kan.kan2.basis import MinimalSplineBasis              # noqa: E402
from minimal_kan.kan2.generating import Poly, Trig                 # noqa: E402
from minimal_kan.kan2.families import TExp, ExpPair, Hyp, ExpTrig  # noqa: E402
from minimal_kan.kan2.competitors import CubicBSplineBasis, ChebyshevBasis  # noqa: E402
from minimal_kan.kan2 import grids, lsq                            # noqa: E402

DT = torch.float64
ADMISSIBLE = {"quarter": None, "node04": None, "mid": {"B", "CB3", "CHEB"}}  # DE-4


def np_(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


class Shifted:
    """b_k(t - c): H(p,p) in the coordinate t - c."""
    def __init__(self, base, c):
        self.base, self.c = base, float(c)

    @property
    def n_basis(self):
        return self.base.n_basis

    def eval(self, t, deriv=0):
        return self.base.eval(torch.as_tensor(t, dtype=DT) - self.c, deriv)


def grid(name, N, eps=None, a=0.0, b=1.0):
    if name == "uniform":
        return grids.uniform(N, a, b)
    if name == "shishkin_right":
        return grids.shishkin_right(N, eps, a=a, b=b)
    if name == "shishkin_both":
        return grids.shishkin_both(N, eps, a=a, b=b)
    if name == "geometric":
        return grids.geometric(N, 0.9, "right", a, b)
    raise ValueError(name)


def basis(gen, x, prm):
    a, b, N = float(x[0]), float(x[-1]), x.numel() - 1
    xr = a + b - torch.flip(x, [0])
    lam = prm.get("lam")
    if gen == "B":
        return MinimalSplineBasis(x, Poly())
    if gen == "TE":
        return lsq.Reflected(MinimalSplineBasis(xr, TExp(lam)), a, b)
    if gen == "EP":
        return lsq.Reflected(MinimalSplineBasis(xr, ExpPair(lam, 2 * lam)), a, b)
    if gen == "H":
        c = 0.5 * (a + b)
        return Shifted(MinimalSplineBasis(x - c, Hyp(lam, lam)), c)
    if gen == "ET":
        return MinimalSplineBasis(x, ExpTrig(prm["alpha"], prm["beta"]))
    if gen == "CB3":
        return CubicBSplineBasis(N - 1, a, b)      # N+2 coefficients, uniform
    if gen == "CHEB":
        return ChebyshevBasis(N + 1, a, b)         # N+2 coefficients, global
    if gen.startswith("T"):
        return MinimalSplineBasis(x, Trig(float(gen[1:])))
    raise ValueError(gen)


def colloc(x, scheme):
    x = np_(x)
    l, h = x[:-1], np.diff(x)
    if scheme == "quarter":
        return np.sort(np.concatenate([l + .25 * h, l + .75 * h]))
    if scheme == "mid":
        return l + .5 * h
    if scheme == "node04":       # theta=0.4 in layer coordinate s=1-t
        return np.sort(np.concatenate([x, l + .6 * h]))
    raise ValueError(scheme)


def test_grid(a, b, layers=()):
    parts = [np.linspace(a, b, 4001)] + [np.linspace(l, r, 1001) for l, r in layers]
    return np.unique(np.concatenate(parts))


def run_cell(bas, coeffs, f, bc, cp, u, du, d2u, T, masks):
    t0 = time.perf_counter()
    if not np.isfinite(lsq.design(bas, cp)).all():
        raise FloatingPointError("non-finite basis values at collocation points")
    s = lsq.solve_linear_ode(bas, coeffs, f, cp, bc)
    c = s["coeffs"]
    uh, ue = lsq.evaluate(bas, c, T), u(T)
    bad = ~np.isfinite(np_(uh))
    if bad.any():   # N4 (r2): finiteness on the test grid, not only at collocation points
        raise FloatingPointError("non-finite solution on the test grid (%d of %d points)"
                                 % (int(bad.sum()), bad.size))
    jf = lambda v: float(v) if np.isfinite(v) else None   # r3: inf -> null in JSON
    r = {"n_coef": bas.n_basis, "n_rows": len(cp) + len(bc),
         "cond": jf(s["cond"]), "rank": s["rank"], "n_degen": int(s["n_degen"]),
         "cond_raw": jf(s["cond_raw"]), "cond_rownorm": jf(s["cond_rownorm"]),
         "coef_max": jf(s["coef_max"])}
    r["E"], r["E_abs"] = lsq.rel_l2(uh, ue)
    r["E_linf"] = lsq.rel_linf(uh, ue)[0]
    for k, m in masks.items():
        r[k] = lsq.rel_l2(uh[m], ue[m])[0]
    r["E_d1"] = lsq.deriv_error(bas, c, T, du(T), 1)[0]
    if d2u is not None:
        r["E_d2"] = lsq.deriv_error(bas, c, T, d2u(T), 2)[0]
    c0, _ = lsq.fit_edge(bas, T, ue)
    u0 = lsq.evaluate(bas, c0, T)
    r["E0"] = lsq.rel_l2(u0, ue)[0]
    for k, m in masks.items():
        r[k.replace("E_", "E0_")] = lsq.rel_l2(u0[m], ue[m])[0]
    badk = [k for k, v in r.items() if k.startswith("E") and not np.isfinite(v)]
    if badk:   # N4 (r2): u_h finite but metrics overflow (|u_h| huge) -> error, not ok
        raise FloatingPointError("non-finite error on the test grid: %s; max|u_h|=%.3g, cond=%s"
                                 % (",".join(badk), float(np.nanmax(np.abs(np_(uh)))), r["cond"]))
    r["t_sec"] = time.perf_counter() - t0
    return r


def stamp(script, params):
    lib = ["basis", "families", "generating", "lsq", "grids", "competitors"]
    files = [Path(script), Path(__file__)] + [ROOT / "src/minimal_kan/kan2" / f"{m}.py" for m in lib]
    return {"sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "git": "unavailable", "python": sys.version.split()[0],
            "numpy": np.__version__, "torch": torch.__version__,
            "platform": platform.platform(), "stochastic": False,
            "noise_floor": {"value": 1e-13, "origin": "rules/ml-experiment-rules.md p.7 default"},
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "params": params}


def dump(path, st, recs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"stamp": st, "records": recs}, indent=1, default=float))


from es_exact import es1_exact, sympy_checks  # noqa: E402,F401
