"""EQ1: f=Bc (coef), f=B Lam v (nodal); grad=Hv-g, H=Lam^T G Lam (=KANLayer2, 1 edge)."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import hashlib, math, platform, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = _P.REPO
from minimal_kan.kan2.basis import MinimalSplineBasis
from minimal_kan.kan2.generating import Poly, Trig   
from minimal_kan.kan2.qi import make_qi              
from minimal_kan.kan2 import grids                   

DT, A0, B0, NT = torch.float64, -1.0, 1.0, 2000
VARS = ["coef", "theta", "interp", "schoenberg", "nodes"]
GENS = {"B": lambda: Poly(), "T2": lambda: Trig(2.0)}
_F = {"f1": (lambda t: np.sin(2 * t), lambda t: 2 * np.cos(2 * t)),
      "f2": (lambda t: np.exp(t) * np.sin(5 * t),
             lambda t: np.exp(t) * (np.sin(5 * t) + 5 * np.cos(5 * t))),
      "f3": (lambda t: np.tanh(20 * (t - .3)),
             lambda t: 20 / np.cosh(20 * (t - .3)) ** 2)}
_SUP = {k: np.abs(f(np.linspace(A0, B0, 200001))).max() for k, (f, _) in _F.items()}

def T(a):
    return torch.as_tensor(np.asarray(a), dtype=DT)

def lstsq(B, y):
    return torch.linalg.lstsq(B, y[:, None], driver="gelsd").solution[:, 0]


def setup(gen, n):
    bas = MinimalSplineBasis(grids.uniform(n, A0, B0), GENS[gen]())
    out = {"coef": (torch.eye(bas.n_basis, dtype=DT), None)}
    for k in VARS[1:]:
        q = make_qi(k, bas)
        out[k] = (q.matrix().detach().clone(), bas.eval(q.points()).detach())
    return bas, out


class Cell:
    def __init__(self, bas, fname, n, K, sigma, noise_seed):
        f, df = _F[fname]
        s = _SUP[fname]
        self.data_seed, self.K, self.Kv = 1000 * n + K, K, max(2, math.ceil(.25 * K))
        rd = np.random.default_rng(self.data_seed)
        t, tv = np.sort(rd.uniform(A0, B0, K)), np.sort(rd.uniform(A0, B0, self.Kv))
        rn = np.random.default_rng(noise_seed)
        self.y = T(f(t) / s + sigma * rn.standard_normal(K))
        self.yv = T(f(tv) / s + sigma * rn.standard_normal(self.Kv))
        self.B, self.Bv = bas.eval(T(t)).detach(), bas.eval(T(tv)).detach()
        tt = np.linspace(A0, B0, NT)
        self.Bt, self.Bd = bas.eval(T(tt)).detach(), bas.eval(T(tt), 1).detach()
        self.ft, self.dft = T(f(tt) / s), T(df(tt) / s)
        self.Gt, self.ff = self.Bt.T @ self.Bt / NT, (self.ft @ self.ft / NT).item()
        self.G, self.b = self.B.T @ self.B / K, self.B.T @ self.y / K
        self.c_lsq = lstsq(self.B, self.y)
        self.E_lsq = self.err(self.c_lsq)

    def err(self, c, d=0):
        Bt, F = (self.Bt, self.ft) if d == 0 else (self.Bd, self.dft)
        return ((Bt @ c - F).norm() / F.norm()).item()

    def dist(self, c, ref=None):
        e = c - (self.c_lsq if ref is None else ref)
        return math.sqrt(max((e @ self.Gt @ e).item(), 0.0) / self.ff)

    def val(self, c):
        return ((self.Bv @ c - self.yv).norm() / self.yv.norm()).item()


def spectrum(H):
    ev = torch.linalg.eigvalsh(H)
    lm = ev.max().item()
    return lm, ev[ev > 1e-12 * lm].min().item()


def train(cell, Lam, H, g, opt, eta, max_steps=20000, v0=None, ref=None):
    v = torch.zeros(H.shape[0], dtype=DT) if v0 is None else v0.clone()
    v.requires_grad_()
    o = torch.optim.Adam([v], lr=1e-2, betas=(.9, .999), eps=1e-8) if opt == "adam" else None
    tol, dstop = 1e-6, 1e-10   # A-18: k_tol at dist<=1e-6; stop at dist<=1e-10
    k_tol, stop, t0 = None, "max_steps", time.perf_counter()
    with torch.no_grad():
        for k in range(max_steps + 1):
            gr = H @ v - g
            gn = gr.norm().item()
            dk = cell.dist(Lam @ v, ref)
            if k_tol is None and dk <= tol:
                k_tol = k
            if dk <= dstop:
                stop = "dist"
                break
            if gn < 1e-14 or not gn < 1e100:
                stop = "grad" if gn < 1e-14 else "diverged"
                break
            if k == max_steps:
                break
            if o:
                v.grad = gr
                o.step()
            else:
                v -= eta * gr
    return v.detach(), dict(steps=k, stop_reason=stop, grad_norm=gn, k_tol=k_tol,
                            time_s=time.perf_counter() - t0)


def metrics(cell, var, Lam, A, v, Lp=None):
    c = Lam @ v
    r = dict(E=cell.err(c), E_deriv=cell.err(c, 1), dist=cell.dist(c), val=cell.val(c),
             d_rel=None, delta_nod=None, ker_proj=None)
    if A is not None:
        w, nv, ni = A @ c - v, v.norm().item(), v.abs().max().item()
        if ni > 0:
            r["delta_nod"] = w.abs().max().item() / ni
            if var != "schoenberg":
                r["d_rel"] = w.norm().item() / nv
        if Lp is not None:
            r["ker_proj"] = (v - Lp @ c).norm().item()
    return r


def stamp():
    here = Path(__file__).parent
    fs = sorted((ROOT / "src" / "minimal_kan" / "kan2").glob("*.py")) + [here / f for f in
                                                       ("eq_common.py", "run_eq1.py", "eq1_reg.py")]
    return dict(sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in fs if p.exists()},
                torch=torch.__version__, numpy=np.__version__,
                python=platform.python_version(), machine=platform.machine(),
                threads=torch.get_num_threads())
