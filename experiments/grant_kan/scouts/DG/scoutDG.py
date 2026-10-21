"""Scouts D and G (exploratory, not a protocol). Rule: papers/grant-kan/paper-ml/results/scouts/scoutDG-rule.md"""
import json, os, sys
import numpy as np, scipy.linalg as sl, torch
from scipy.interpolate import BSpline
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "T-ML-12", "scripts"))
import scout2_run as S
from grant_bench import edges12 as E
torch.set_num_threads(1)


def phi_fun(fam, mu=0.0, g=0.0):
    if fam == "B":
        return (lambda u: np.stack([np.ones_like(u), u, u * u]),
                lambda u: np.stack([0 * u, np.ones_like(u), 2 * u]))
    e = lambda u: np.exp(-mu * u)
    f = lambda u: np.stack([np.ones_like(u), e(u) * np.cos(g * u) - 1, e(u) * np.sin(g * u)])
    df = lambda u: np.stack([0 * u, e(u) * (-mu * np.cos(g * u) - g * np.sin(g * u)),
                             e(u) * (-mu * np.sin(g * u) + g * np.cos(g * u))])
    return f, df


def ms_design(nodes, t, fam, mu=0.0, g=0.0):
    """Theorem 2.1 of paper M on an arbitrary extended grid nodes=x_{-2..n+2}; columns j=-2..n-1."""
    f, df = phi_fun(fam, mu, g)
    n = len(nodes) - 5
    F = np.zeros((t.size, n + 2))
    for jj in range(n + 2):
        c = nodes[jj + 1]
        x = nodes[jj:jj + 4] - c
        P, D = f(x), df(x)
        d = [np.cross(P[:, i], D[:, i]) for i in range(4)]
        def a(i):
            al = (d[i + 2] @ P[:, i + 1]) / (d[i + 2] @ D[:, i + 1])
            return P[:, i + 1] - al * D[:, i + 1]
        a0, a1 = a(0), a(1)
        Phi = f(t - c)
        m0 = (t >= nodes[jj]) & (t < nodes[jj + 1])
        m1 = (t >= nodes[jj + 1]) & (t < nodes[jj + 2])
        m2 = (t >= nodes[jj + 2]) & (t < nodes[jj + 3])
        F[m0, jj] = (d[0] @ Phi[:, m0]) / (d[0] @ a0)
        F[m1, jj] = (d[0] @ Phi[:, m1]) / (d[0] @ a0) - (d[0] @ a1) / (d[0] @ a0) * (d[1] @ Phi[:, m1]) / (d[1] @ a1)
        F[m2, jj] = (d[3] @ Phi[:, m2]) / (d[3] @ a0)
    return F


def ext(core):
    h0, h1 = core[1] - core[0], core[-1] - core[-2]
    return np.concatenate([[core[0] - 2 * h0, core[0] - h0], core, [core[-1] + h1, core[-1] + 2 * h1]])


def graded_core(n, kinks, w=0.02):
    xs = np.linspace(-1, 1, 200001)
    beta = 2.0 / (max(len(kinks), 1) * w * np.sqrt(np.pi))
    M = 1 + beta * sum(np.exp(-((xs - k) / w) ** 2) for k in kinks)
    C = np.concatenate([[0], np.cumsum((M[1:] + M[:-1]) / 2 * np.diff(xs))]); C /= C[-1]
    x = np.interp(np.linspace(0, 1, n + 1), C, xs); x[0], x[-1] = -1.0, 1.0
    return x


def bspl_design(core, t, k):
    h0, h1 = core[1] - core[0], core[-1] - core[-2]
    kn = np.concatenate([core[0] - h0 * np.arange(k, 0, -1), core, core[-1] + h1 * np.arange(1, k + 1)])
    return BSpline.design_matrix(np.clip(t, core[0], core[-1] - 1e-13), kn, k).toarray()


def err(Ftr, ytr, Fte, yte):
    c = sl.lstsq(Ftr, ytr, lapack_driver="gelsy")[0]
    return float(np.sqrt(np.mean((Fte @ c - yte) ** 2)))


def check():
    core = np.linspace(-1, 1, 21); nd = ext(core); t = np.linspace(-1, 1 - 1e-9, 3001)
    for fam, kw, sh in (("B", {}, {"family": "B"}), ("ET", dict(mu=1.7, g=6.0), {"family": "ET", "mu": 1.7, "gamma": 6.0})):
        A = ms_design(nd, t, fam, **kw); L = E.features(E.spec("ms", 22, **sh), t)
        print("check", fam, float(np.max(np.abs(A - L))), "PU", float(np.max(np.abs(A.sum(1) - 1))), flush=True)
    A = ms_design(ext(graded_core(40, [0.137])), t, "ET", 1.7, 6.0)
    print("graded PU", float(np.max(np.abs(A.sum(1) - 1))), flush=True)


def scoutG():
    out = {}
    for name, cfg in S.targets().items():
        if not name.startswith("dosc"):
            continue
        xs = np.linspace(-1, 1, 200001); scale = float(np.max(np.abs(S.raw_f(cfg, xs))))
        g = lambda s, n: np.random.default_rng(s).uniform(-1, 1, size=n)
        xtr, xte = g(1, S.N_TR), g(3, S.N_TE)
        ytr, yte = S.raw_f(cfg, xtr) / scale, S.raw_f(cfg, xte) / scale
        lam = float(np.hypot(cfg["mu"], cfg["omega"]))
        res = {}
        for P in (25, 49, 97, 193, 385):
            for grid in ("uni", "graded"):
                core = np.linspace(-1, 1, P - 1) if grid == "uni" else graded_core(P - 2, cfg["kinks"])
                nd = ext(core); r = {}
                if lam * np.max(np.diff(nd)) <= 2:
                    r["ms_oracle"] = err(ms_design(nd, xtr, "ET", cfg["mu"], cfg["omega"]), ytr,
                                         ms_design(nd, xte, "ET", cfg["mu"], cfg["omega"]), yte)
                r["B2"] = err(ms_design(nd, xtr, "B"), ytr, ms_design(nd, xte, "B"), yte)
                c3 = np.linspace(-1, 1, P - 2) if grid == "uni" else graded_core(P - 3, cfg["kinks"])
                r["B3"] = err(bspl_design(c3, xtr, 3), ytr, bspl_design(c3, xte, 3), yte)
                res[f"{grid}_{P}"] = r
        s2 = json.load(open(os.path.join(S.OUT, f"{name}.json")))
        ref = {f"{r['method']}_{r['P']}": r["test"] for r in s2["rows"] if r.get("status") == "ok"}
        out[name] = dict(res=res, fper={P: ref.get(f"fourier_per_{P}") for P in (25, 49, 97, 193, 385)},
                         ms_uni_sel={P: ref.get(f"ms_{P}") for P in (25, 49, 97, 193, 385)})
        print("G", name, flush=True)
    json.dump(out, open(os.path.join(HERE, "G.json"), "w"), indent=1)


def train_lin(F, y, W0, steps=3000, lr=1e-2):
    W = torch.tensor(W0, requires_grad=True); Ft, yt = torch.tensor(F), torch.tensor(y)
    opt = torch.optim.Adam([W], lr=lr)
    for _ in range(steps):
        opt.zero_grad(); ((Ft @ W - yt) ** 2).mean().backward(); opt.step()
    return W.detach().numpy()


def scoutD():
    tg = {"d1": lambda x: np.sin(13.07 * x + 0.3), "d2": lambda x: np.exp(-1.7 * x) * np.sin(13.07 * x + 0.3),
          "d3": lambda x: 1 / (1 + 25 * x * x)}
    sel = {"d1": {"family": "T", "gamma": 12.445079348883239},
           "d2": {"family": "ET", "mu": 1.0, "gamma": 12.445079348883239}, "d3": {"family": "B"}}
    xs = np.linspace(-1, 1, 20001); out = {}
    for tn, f in tg.items():
        feats = {"ms": lambda t: E.features(E.spec("ms", 25, **sel[tn]), t),
                 "B2": lambda t: E.features(E.spec("ms", 25, family="B"), t),
                 "B3": lambda t: E.features(E.spec("bspl", 25, k=3), t),
                 "rbf": lambda t: E.features(E.spec("rbf", 25, width_ratio=1.0), t),
                 "cheb": lambda t: E.features(E.spec("cheb", 25), t),
                 "fper": lambda t: E.features(E.spec("fourier", 25, period=2.2), t)}
        sc = float(np.max(np.abs(f(xs)))); y = lambda x: f(x) / sc
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed)
            x1, x2, t1, t2 = rng.uniform(-1, 0, 2000), rng.uniform(0, 1, 2000), rng.uniform(-1, 0, 4000), rng.uniform(0, 1, 4000)
            for m, fe in feats.items():
                W1 = train_lin(fe(x1), y(x1), np.random.default_rng(seed).normal(0, 0.01, 25))
                e11 = float(np.sqrt(np.mean((fe(t1) @ W1 - y(t1)) ** 2)))
                W2 = train_lin(fe(x2), y(x2), W1)
                e12 = float(np.sqrt(np.mean((fe(t1) @ W2 - y(t1)) ** 2)))
                e22 = float(np.sqrt(np.mean((fe(t2) @ W2 - y(t2)) ** 2)))
                out[f"{tn}|{m}|{seed}"] = [e11, e12, e22]
            torch.manual_seed(seed)
            net = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)).double()
            opt = torch.optim.Adam(net.parameters(), lr=1e-2)
            T = lambda x: torch.tensor(x[:, None])
            def fit(x):
                for _ in range(3000):
                    opt.zero_grad(); ((net(T(x)) - T(y(x))) ** 2).mean().backward(); opt.step()
            ev = lambda x: float(torch.sqrt(((net(T(x)) - T(y(x))) ** 2).mean()))
            fit(x1); e11 = ev(t1); fit(x2)
            out[f"{tn}|mlp|{seed}"] = [e11, ev(t1), ev(t2)]
        print("D", tn, flush=True)
    json.dump(out, open(os.path.join(HERE, "D.json"), "w"), indent=1)


if __name__ == "__main__":
    {"check": check, "G": scoutG, "D": scoutD}[sys.argv[1]]()
    print("DONE", sys.argv[1], flush=True)
