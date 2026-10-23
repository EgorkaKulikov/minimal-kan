"""Scout D2 core (exploratory). Rule: papers/grant-kan/paper-ml/results/scouts/scoutD2-rule.md"""
import os, sys, math
import numpy as np, torch, scipy.linalg as sl
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "T-ML-12", "scripts"))
import scout2_run as S
from grant_bench import edges12 as E
from minimal_spline_basis import MinimalSplineBasis
torch.set_num_threads(1)
DT = torch.float64

W1 = 13.07       # choose_omega(20)
W2 = 6.5975      # choose_omega(13)
TASKS = [(-1.0, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 1.0)]
F1D = {"c1": lambda x: np.sin(W1 * x + 0.3),
       "c2": lambda x: np.exp(-1.7 * x) * np.sin(W1 * x + 0.3),
       "c3": lambda x: 1.0 / (1.0 + 25 * x * x)}
F2D = {"a1": lambda x1, x2: np.sin(W1 * x1 + 0.3) + np.exp(-1.7 * x2) * np.sin(W2 * x2),
       "a2": lambda x1, x2: 1.0 / (1.0 + 25 * x1 * x1) + np.sin(W1 * x2 + 0.3)}
RBF_W = (0.5, 1.0, 2.0)
F_PER = (2.0, 2.1, 2.2, 2.35, 2.5)
METHODS = ("ms", "B2", "B3", "rbf", "cheb", "four")


def scale1(f):
    xs = np.linspace(-1, 1, 20001); return float(np.max(np.abs(f(xs))))


def scale2(f):
    g = np.linspace(-1, 1, 801); X1, X2 = np.meshgrid(g, g); return float(np.max(np.abs(f(X1, X2))))


def tfeat(method, K, shape):
    """t (torch 1-D, values in [-1,1]) -> (len, K) features, differentiable in t."""
    if method in ("ms", "B2"):
        sh = shape if method == "ms" else {"family": "B"}
        b = MinimalSplineBasis(E.ms_config(E.spec("ms", K, **sh)))
        return lambda t: b.basis(t.clamp(-1.0, 1.0))
    if method == "B3":
        G = K - 3; h = 2.0 / G; left = -1.0 - 3 * h
        j = torch.arange(K, dtype=DT)
        def N3(u):
            u = u.clamp(0.0, 4.0)
            p1 = u ** 3 / 6
            p2 = (-3 * u ** 3 + 12 * u ** 2 - 12 * u + 4) / 6
            p3 = (3 * u ** 3 - 24 * u ** 2 + 60 * u - 44) / 6
            p4 = (4 - u) ** 3 / 6
            return torch.where(u < 1, p1, torch.where(u < 2, p2, torch.where(u < 3, p3, p4)))
        return lambda t: N3((t.clamp(-1.0, 1.0)[:, None] - (left + j[None, :] * h)) / h)
    if method == "rbf":
        c = torch.linspace(-1.0, 1.0, K, dtype=DT); w = shape.get("width_ratio", 1.0) * 2.0 / (K - 1)
        return lambda t: torch.exp(-((t[:, None] - c[None, :]) / w) ** 2)
    if method == "cheb":
        def f(t):
            x = t.clamp(-1.0, 1.0); T = [torch.ones_like(x), x]
            for _ in range(2, K):
                T.append(2 * x * T[-1] - T[-2])
            return torch.stack(T[:K], 1)
        return f
    if method == "four":
        J = (K - 1) // 2; per = shape.get("period", 2.2)
        k = torch.arange(1, J + 1, dtype=DT) * (2 * math.pi / per)
        return lambda t: torch.cat([torch.ones(t.shape[0], 1, dtype=DT), torch.cos((t + 1.0)[:, None] * k),
                                    torch.sin((t + 1.0)[:, None] * k)], 1)
    raise ValueError(method)


def npfeat(method, K, shape, x):
    with torch.no_grad():
        return tfeat(method, K, shape)(torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=DT)).numpy()


def check_feats():
    x = np.linspace(-1, 1, 1001)
    for m, kind, sh in (("B3", "bspl", {"k": 3}), ("rbf", "rbf", {"width_ratio": 1.0}), ("cheb", "cheb", {}),
                        ("four", "fourier", {"period": 2.2}), ("ms", "ms", {"family": "T", "gamma": 6.0})):
        for K in (13, 25):
            d = np.abs(npfeat(m, K, sh, x) - E.features(E.spec(kind, K, **sh), x)).max()
            print("check", m, K, f"{d:.1e}", flush=True)


def lsq_val(Ftr, ytr, Fva, yva):
    c = sl.lstsq(Ftr, ytr, lapack_driver="gelsy")[0]
    return float(np.sqrt(np.mean((Fva @ c - yva) ** 2)))


def cands(method):
    if method == "rbf":
        return [{"width_ratio": w} for w in RBF_W]
    if method == "four":
        return [{"period": p} for p in F_PER]
    return [{}]


def select1d(method, K, xtr, ytr, xva, yva):
    if method == "ms":
        r = S.ms_two_stage(K, xtr, ytr, xva, yva, xva, yva)
        return r["shape"] if r else {"family": "B"}
    best = None
    for sh in cands(method):
        e = lsq_val(npfeat(method, K, sh, xtr), ytr, npfeat(method, K, sh, xva), yva)
        if best is None or e < best[0]:
            best = (e, sh)
    return best[1]


def ms_cands_full(K):
    return [sh for sh in S.ms_stage1() if S.admissible_ms(sh, K)]


def _val2(method, K, shp, Xtr, ytr, Xva, yva):
    Ftr = np.hstack([npfeat(method, K, shp[q], Xtr[:, q]) for q in (0, 1)])
    Fva = np.hstack([npfeat(method, K, shp[q], Xva[:, q]) for q in (0, 1)])
    return lsq_val(Ftr, ytr, Fva, yva)


def select2d(method, K, Xtr, ytr, Xva, yva):
    """Coordinate-wise selection for the additive model, one sweep from the default."""
    default = {"family": "B"} if method == "ms" else cands(method)[0]
    shp = [default, default]
    if method in ("B2", "B3", "cheb"):
        return shp
    for i in (0, 1):
        best = None
        for sh in (ms_cands_full(K) if method == "ms" else cands(method)):
            trial = list(shp); trial[i] = sh
            e = _val2(method, K, trial, Xtr, ytr, Xva, yva)
            if np.isfinite(e) and (best is None or e < best[0]):
                best = (e, sh)
        shp[i] = best[1]
        if method == "ms" and shp[i]["family"] in ("T", "ET", "H"):
            key = "p" if shp[i]["family"] == "H" else "gamma"
            best = None
            for sh in [shp[i]] + [{**shp[i], key: shp[i][key] * m} for m in S.STAGE2_MULT]:
                if not S.admissible_ms(sh, K):
                    continue
                trial = list(shp); trial[i] = sh
                e = _val2(method, K, trial, Xtr, ytr, Xva, yva)
                if best is None or e < best[0]:
                    best = (e, sh)
            shp[i] = best[1]
    return shp
