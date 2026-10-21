"""Scout D2 runner. usage: python d2run.py <block> <seed>   block in {check, 1d, 2d1, 2d5}"""
import json, os, sys, time, copy
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2core import *

STEPS = 1500
LR = 1e-2
NTR, NTE, NBUF = 1000, 2000, 50


def task_data(seed, t, dim):
    rng = np.random.default_rng(1000 * seed + t)
    lo, hi = TASKS[t]
    x = rng.uniform(lo, hi, size=(NTR + NTE, dim))
    return x[:NTR], x[NTR:]


# ---------------- models ----------------
class Edge1(torch.nn.Module):
    def __init__(self, method, K, shape, seed):
        super().__init__()
        self.f = tfeat(method, K, shape)
        g = torch.Generator().manual_seed(seed)
        self.c = torch.nn.Parameter(torch.randn(K, generator=g, dtype=DT) * 0.01)

    def forward(self, x):
        return self.f(x[:, 0]) @ self.c


class KAN21(torch.nn.Module):
    def __init__(self, method, K, shapes, seed):
        super().__init__()
        self.fs = [tfeat(method, K, shapes[0]), tfeat(method, K, shapes[1])]
        g = torch.Generator().manual_seed(seed)
        self.c = torch.nn.Parameter(torch.randn(2, K, generator=g, dtype=DT) * 0.01)

    def forward(self, x):
        return self.fs[0](x[:, 0]) @ self.c[0] + self.fs[1](x[:, 1]) @ self.c[1]


class KAN251(torch.nn.Module):
    def __init__(self, method, K, shapes, seed):
        super().__init__()
        self.f1 = [tfeat(method, K, shapes[0]), tfeat(method, K, shapes[1])]
        self.f2 = tfeat(method, K, {"family": "B"} if method == "ms" else shapes[0])
        g = torch.Generator().manual_seed(seed)
        self.c1 = torch.nn.Parameter(torch.randn(2, 5, K, generator=g, dtype=DT) * 0.1)
        self.c2 = torch.nn.Parameter(torch.randn(5, K, generator=g, dtype=DT) * 0.1)

    def forward(self, x):
        h = torch.einsum("nk,jk->nj", self.f1[0](x[:, 0]), self.c1[0]) + \
            torch.einsum("nk,jk->nj", self.f1[1](x[:, 1]), self.c1[1])
        h = torch.tanh(h)
        return sum(self.f2(h[:, j]) @ self.c2[j] for j in range(5))


def mlp(dim, n_params, seed):
    torch.manual_seed(seed)
    # one hidden layer tanh, width chosen to match parameter count: (dim+2)*w + 1
    w = max(2, round((n_params - 1) / (dim + 2)))
    return torch.nn.Sequential(torch.nn.Linear(dim, w), torch.nn.Tanh(), torch.nn.Linear(w, 1)).double(), w


# ---------------- training with CL remedies ----------------
def train_task(model, X, y, buf, remedy, ewc_state, lam):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt, yt = torch.as_tensor(X, dtype=DT), torch.as_tensor(y, dtype=DT)
    if remedy == "replay" and buf:
        Xb = torch.as_tensor(np.vstack([b[0] for b in buf]), dtype=DT)
        yb = torch.as_tensor(np.concatenate([b[1] for b in buf]), dtype=DT)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = ((model(Xt).reshape(-1) - yt) ** 2).mean()
        if remedy == "replay" and buf:
            loss = loss + ((model(Xb).reshape(-1) - yb) ** 2).mean()
        if remedy == "ewc" and ewc_state:
            for F, p0 in ewc_state:
                loss = loss + lam / 2 * sum(((p - q) ** 2 * f).sum() for p, q, f in zip(model.parameters(), p0, F))
        loss.backward(); opt.step()


def fisher(model, X, y):
    Xt, yt = torch.as_tensor(X, dtype=DT), torch.as_tensor(y, dtype=DT)
    model.zero_grad(); ((model(Xt).reshape(-1) - yt) ** 2).mean().backward()
    F = [p.grad.detach() ** 2 + 1e-12 for p in model.parameters()]
    F = [f / max(float(torch.cat([g.flatten() for g in F]).max()), 1e-300) for f in F]
    return F, [p.detach().clone() for p in model.parameters()]


def rmse(model, X, y):
    with torch.no_grad():
        return float(torch.sqrt(((model(torch.as_tensor(X, dtype=DT)).reshape(-1) - torch.as_tensor(y, dtype=DT)) ** 2).mean()))


def run_sequence(make, data, remedy, lam=0.0, reselect=None):
    model = make(); T = len(data); R = np.full((T, T), np.nan); buf = []; ewc_state = []
    for i, (Xtr, ytr, Xte, yte) in enumerate(data):
        if reselect is not None and i > 0:
            model = reselect(model, i)
        train_task(model, Xtr, ytr, buf, remedy, ewc_state, lam)
        for j in range(T):
            R[i, j] = rmse(model, data[j][2], data[j][3])
        rng = np.random.default_rng(i)
        idx = rng.choice(len(ytr), NBUF, replace=False)
        buf.append((Xtr[idx], ytr[idx]))
        if remedy == "ewc":
            ewc_state.append(fisher(model, Xtr, ytr))
    return R


def metrics(R):
    T = R.shape[0]
    acc = float(np.mean(R[T - 1]))
    bwt = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
    fr = [float(R[T - 1, j] / R[j, j]) for j in range(T - 1)]
    return dict(R=R.tolist(), ACC=acc, BWT=bwt, Fmed=float(np.median(fr)))
