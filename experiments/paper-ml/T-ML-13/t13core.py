"""T-ML-13 (continual learning) core: tasks, targets, edge models, replay, EWC, metrics.

Protocol: Scientific Agents/papers/grant-kan/paper-ml/protocols/T-ML-13-p2.md + -p3.md (frozen
before any run). Pure functions where possible so that unit tests can check metrics, selection
(no test data), the replay buffer and the EWC penalty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from minimal_kan.bench.grant_bench import edges12 as E
from minimal_kan.bench.grant_bench import modeL12_cfg as C
from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis
from minimal_kan.core.generating_local import make_generating_stable  # p3 amendment (b2): stable T/H frames, c777ff5

DT = torch.float64
TASKS: Tuple[Tuple[float, float], ...] = ((-1.0, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 1.0))
N_FIT, N_VAL, N_TEST = 800, 200, 2000
SIGMA_REF = 0.3
# p3 pilot rules (declared before counting), applied after the pilot (2026-10-22):
#  lambda: 6/12 selections at an edge (both edges hit: 1e-2 four times, 1e6 twice) > 25 %
#          -> grid extended by one decade towards each hit edge: 1e-3 ... 1e7 (11 values);
#  buffer: B = 200 chosen in 21/21 pairs > 75 % -> 500 added.
LAMBDA_GRID = tuple(10.0 ** k for k in range(-3, 8))       # 1e-3 ... 1e7, 11 values
BUFFER_GRID = (50, 200, 500)
STEPS = 1500
NOMINAL = (6.0, 12.0, 18.0)


# ----------------------------------------------------------------------------- targets
def lattice_gammas() -> List[float]:
    from minimal_kan.bench.grant_bench import lattice12 as L
    out = []
    for c in L.phi_lattice():
        if c["family"] == "T":
            out.append(float(c["gamma"]))
        if c["family"] == "ET" and L.et_admissible(c):
            out.append(float(c["gamma"]))
    return sorted(out)


def choose_omega(nominal: float) -> float:
    """Smallest |m - 1| (step 0.001, <= 0.2) with distance >= 5 % to every lattice gamma (deterministic)."""
    gs = lattice_gammas()
    for k in range(0, 201):
        for m in ((1 + k / 1000.0), (1 - k / 1000.0)):
            w = nominal * m
            if all(abs(w - g) / w >= 0.05 for g in gs):
                return round(w, 4)
    raise RuntimeError(f"no admissible frequency near {nominal}")


def omegas() -> Dict[str, float]:
    lo, mid, hi = (choose_omega(w) for w in NOMINAL)
    return {"low": lo, "mid": mid, "high": hi}


def s_fn(w): return lambda x: np.sin(w * x + 0.3)
def d_fn(w): return lambda x: np.exp(-x) * np.sin(w * x + 0.3)
def runge(x): return 1.0 / (1.0 + 25.0 * x * x)
def kink(x): return np.abs(x - 0.3)


def _sup1(f) -> float:
    xs = np.linspace(-1.0, 1.0, 20001)
    return float(np.max(np.abs(f(xs))))


def _sup2(f) -> float:
    g = np.linspace(-1.0, 1.0, 801)
    X1, X2 = np.meshgrid(g, g)
    return float(np.max(np.abs(f(X1, X2))))


def target(name: str) -> Tuple[int, Callable]:
    """(input dim, f normalised to sup|f| = 1 on [-1, 1]^d) for a declared target name."""
    W = omegas()
    one = {"s_low": s_fn(W["low"]), "s_mid": s_fn(W["mid"]), "s_high": s_fn(W["high"]),
           "d_low": d_fn(W["low"]), "d_mid": d_fn(W["mid"]), "d_high": d_fn(W["high"]),
           "R": runge, "k": kink}
    if name in one:
        f = one[name]
        s = _sup1(f)
        return 1, (lambda x, f=f, s=s: f(x) / s)
    two = {"a1": lambda a, b: s_fn(W["mid"])(a) + d_fn(W["low"])(b),
           "a2": lambda a, b: s_fn(W["low"])(a) + s_fn(W["mid"])(b),
           "a3": lambda a, b: d_fn(W["mid"])(a) + d_fn(W["low"])(b),
           "a4": lambda a, b: runge(a) + s_fn(W["mid"])(b)}
    f = two[name]
    s = _sup2(f)
    return 2, (lambda a, b, f=f, s=s: f(a, b) / s)


# ----------------------------------------------------------------------------- data
@dataclass
class TaskData:
    fit: Tuple[np.ndarray, np.ndarray]
    val: Tuple[np.ndarray, np.ndarray]
    test: Tuple[np.ndarray, np.ndarray]


def make_tasks(name: str, seed: int, drift: str = "diag") -> List[TaskData]:
    """Four drifting tasks; data seed = run seed, identical for all methods (rule 14)."""
    dim, f = target(name)
    rng = np.random.default_rng(1000 + seed)
    out = []
    for lo, hi in TASKS:
        def draw(n, lo=lo, hi=hi):
            if dim == 1:
                x = rng.uniform(lo, hi, size=(n, 1))
                return x, f(x[:, 0])
            x1 = rng.uniform(lo, hi, size=n)
            x2 = rng.uniform(lo, hi, size=n) if drift == "diag" else rng.uniform(-1, 1, size=n)
            x = np.stack([x1, x2], 1)
            return x, f(x1, x2)
        out.append(TaskData(fit=draw(N_FIT), val=draw(N_VAL), test=draw(N_TEST)))
    return out


# ----------------------------------------------------------------------------- feature maps (torch)
def feature_fn(cfg: Dict, K: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """t (1-D tensor) -> (len, K) features, differentiable in t (needed for hidden layers).

    Same definitions as grant_bench.edges12 (checked by a unit test); inputs clamped to [a, b]."""
    s = C.to_spec(cfg, kind_K(cfg, K))
    K = s.K
    a, b = float(s.a), float(s.b)
    p = s.params
    if s.kind == "ms":
        cfg_ms = E.ms_config(s)
        # p3 implementation amendment (2026-10-22, before any outcome): stable local frames for T and
        # H_{p,p} (same space by property (T) of paper M; the old frames lose ~(lambda h)^2).
        basis = MinimalSplineBasis(cfg_ms, generating=make_generating_stable(cfg_ms))
        return lambda t: basis.basis(t.clamp(a, b))
    if s.kind == "bspl":
        k = int(p.get("k", 3))
        assert k == 3, "only cubic B-splines are used (B3)"
        G = K - 3
        h = (b - a) / G
        left = a - 3 * h
        j = torch.arange(K, dtype=DT)

        def N3(u):
            u = u.clamp(0.0, 4.0)
            p1 = u ** 3 / 6
            p2 = (-3 * u ** 3 + 12 * u ** 2 - 12 * u + 4) / 6
            p3 = (3 * u ** 3 - 24 * u ** 2 + 60 * u - 44) / 6
            p4 = (4 - u) ** 3 / 6
            return torch.where(u < 1, p1, torch.where(u < 2, p2, torch.where(u < 3, p3, p4)))
        return lambda t: N3((t.clamp(a, b)[:, None] - (left + j[None, :] * h)) / h)
    if s.kind == "fourier":
        J = (K - 1) // 2
        per = float(p.get("period", 2.0 * (b - a)))
        fr = torch.arange(1, J + 1, dtype=DT) * (2.0 * math.pi / per)

        def f(t):
            u = (t.clamp(a, b) - a)[:, None] * fr[None, :]
            return torch.cat([torch.ones(t.shape[0], 1, dtype=DT), torch.cos(u), torch.sin(u)], 1)
        return f
    if s.kind == "cheb":
        def f(t):
            x = (2.0 * t.clamp(a, b) - a - b) / (b - a)
            T = [torch.ones_like(x), x]
            for _ in range(2, K):
                T.append(2.0 * x * T[-1] - T[-2])
            return torch.stack(T[:K], 1)
        return f
    if s.kind == "rbf":
        c = torch.linspace(a, b, K, dtype=DT)
        w = float(p.get("width_ratio", 1.0)) * (b - a) / (K - 1)
        return lambda t: torch.exp(-((t.clamp(a, b)[:, None] - c[None, :]) / w) ** 2)
    raise ValueError(s.kind)


def kind_K(cfg: Dict, K: int) -> int:
    """Largest admissible number of columns <= K for the edge kind (Fourier needs odd K: 12 -> 11),
    as edges12.feasible_K in T-ML-12; the model therefore never exceeds the nominal K."""
    return int(E.feasible_K(str(cfg["kind"]), int(K)))


@torch.no_grad()
def basis_scale(cfg: Dict, K: int) -> float:
    """s_phi = sqrt(mean_x sum_k e_k(x)^2) on 2001 uniform points of [-1, 1]."""
    F = feature_fn(cfg, K)(torch.linspace(-1.0, 1.0, 2001, dtype=DT))
    return float(torch.sqrt((F ** 2).sum(1).mean()))


B_REF = {"kind": "ms", "a": -1.0, "b": 1.0, "family": "B"}


def init_sigma(cfg: Dict, K: int) -> float:
    """Variant (b) of rule 13: sigma = 0.3 s_B(K) / s_phi (one scalar per basis)."""
    return SIGMA_REF * basis_scale(B_REF, K) / basis_scale(cfg, K)


# ----------------------------------------------------------------------------- models
class EdgeLayer(nn.Module):
    """y_q = sum_p g_qp(x_p) + b_q, g_qp = sum_k c_qpk e_k(x_p); one space for all edges."""

    def __init__(self, n_in: int, n_out: int, cfg: Dict, K: int, sigma: float):
        super().__init__()
        self.fe = feature_fn(cfg, K)
        self.coef = nn.Parameter(sigma * torch.randn(n_out, n_in, kind_K(cfg, K), dtype=DT))
        self.bias = nn.Parameter(torch.zeros(n_out, dtype=DT))

    def forward(self, x):
        B, P = x.shape
        F = self.fe(x.reshape(-1)).reshape(B, P, -1)
        return torch.einsum("bpk,qpk->bq", F, self.coef) + self.bias


class KAN(nn.Module):
    """KAN with one edge space (cfg) on all edges; tanh on hidden nodes ([2,5,1])."""

    def __init__(self, widths: Sequence[int], cfg: Dict, K: int):
        super().__init__()
        sig = init_sigma(cfg, K)
        self.layers = nn.ModuleList(EdgeLayer(i, o, cfg, K, sig)
                                    for i, o in zip(widths[:-1], widths[1:]))
        self.init_info = {"sigma": sig}

    def forward(self, x):
        for i, lay in enumerate(self.layers):
            x = lay(x)
            if i < len(self.layers) - 1:
                x = torch.tanh(x)
        return x[:, 0]


class MLP(nn.Module):
    ACT = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}

    def __init__(self, n_in: int, depth: int, width: int, act: str):
        super().__init__()
        w = [n_in] + [width] * depth + [1]
        layers: List[nn.Module] = []
        for i in range(len(w) - 1):
            layers.append(nn.Linear(w[i], w[i + 1], dtype=DT))
            if i < len(w) - 2:
                layers.append(self.ACT[act]())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)[:, 0]


def n_params(m: nn.Module) -> int:
    return sum(q.numel() for q in m.parameters())


def mlp_param_count(n_in: int, depth: int, width: int) -> int:
    w = [n_in] + [width] * depth + [1]
    return sum((w[i] + 1) * w[i + 1] for i in range(len(w) - 1))


def mlp_width(n_in: int, depth: int, target_params: int) -> int:
    """Width with parameter count closest to the KAN's (the +-10 % rule is checked and printed)."""
    return min(range(1, 400), key=lambda w: abs(mlp_param_count(n_in, depth, w) - target_params))


# ----------------------------------------------------------------------------- replay / EWC
class ReplayBuffer:
    """B points per past task, chosen uniformly at random (without replacement) at the end of the task."""

    def __init__(self, B: int, rng: np.random.Generator):
        self.B, self.rng = int(B), rng
        self.xs: List[np.ndarray] = []
        self.ys: List[np.ndarray] = []

    def add_task(self, x: np.ndarray, y: np.ndarray) -> None:
        idx = self.rng.choice(len(x), size=min(self.B, len(x)), replace=False)
        self.xs.append(x[idx])
        self.ys.append(y[idx])

    def data(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.xs:
            return None
        return np.concatenate(self.xs), np.concatenate(self.ys)


def per_sample_jacobian(model: nn.Module, x: np.ndarray) -> torch.Tensor:
    """(N, P) matrix d f(x_n) / d theta (parameters flattened in model.parameters() order).

    Computed by one backward pass per sample: the minimal-spline basis keeps an in-place clip
    counter and is not compatible with torch.func transforms. Since every edge acts on one point at a
    time, the per-sample gradient of the batch-1 output is exactly the Jacobian row."""
    params = list(model.parameters())
    X = torch.as_tensor(x, dtype=DT)
    rows = []
    for n in range(X.shape[0]):
        model.zero_grad(set_to_none=True)
        model(X[n:n + 1]).sum().backward()
        rows.append(torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).reshape(-1)
                               for q in params]))
    model.zero_grad(set_to_none=True)
    return torch.stack(rows)


def fisher_diag(model: nn.Module, x: np.ndarray) -> torch.Tensor:
    """Gauss-Newton diagonal F_i = mean_n (d f(x_n) / d theta_i)^2, normalised by its mean (M3)."""
    J = per_sample_jacobian(model, x)
    F = (J ** 2).mean(0)
    m = float(F.mean())
    return F / (m if m > 0 else 1.0)


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([q.reshape(-1) for q in model.parameters()])


class EWC:
    """One penalty per past task: (lam/2) sum_t sum_i F~_{t,i} (theta_i - theta*_{t,i})^2."""

    def __init__(self, lam: float):
        self.lam = float(lam)
        self.terms: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def add_task(self, model: nn.Module, x: np.ndarray) -> None:
        self.terms.append((fisher_diag(model, x), flat_params(model).detach().clone()))

    def penalty(self, model: nn.Module) -> torch.Tensor:
        th = flat_params(model)
        tot = torch.zeros((), dtype=DT)
        for F, star in self.terms:
            tot = tot + (F * (th - star) ** 2).sum()
        return 0.5 * self.lam * tot


# ----------------------------------------------------------------------------- training
def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=DT)).numpy()


def rmse(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predict(model, x) - y) ** 2)))


def train_task(model, x, y, lr, steps=STEPS, buffer=None, ewc=None) -> Dict:
    """Adam full batch, cosine schedule inside the task; reporting point = minimum of the full
    training loss (with buffer / penalty) over the task (P-A). Divergence: NaN/Inf or best > 10 x first."""
    bd = buffer.data() if buffer is not None else None
    if bd is not None:
        x = np.concatenate([x, bd[0]])
        y = np.concatenate([y, bd[1]])
    X, Y = torch.as_tensor(x, dtype=DT), torch.as_tensor(y, dtype=DT)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    best, best_state, first, diverged = math.inf, None, None, False
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((model(X) - Y) ** 2)
        if ewc is not None and ewc.terms:
            loss = loss + ewc.penalty(model)
        v = float(loss.detach())
        if first is None:
            first = v
        if not math.isfinite(v):
            diverged = True
            break
        if v < best:
            best = v
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        loss.backward()
        opt.step()
        sch.step()
    if best_state is not None:
        model.load_state_dict(best_state)
    if first is not None and math.isfinite(best) and best > 10.0 * first:
        diverged = True
    return {"loss0": first, "loss_best": best, "diverged": diverged}


# ----------------------------------------------------------------------------- metrics
def metrics(R: np.ndarray) -> Dict[str, float]:
    """R[i, j] = test RMSE on task j after training task i (0-based, T x T).

    By analogy with Lopez-Paz & Ranzato 2017, on error: smaller is better; BWT_log > 0 = forgetting.
    """
    T = R.shape[0]
    L = np.log10(np.maximum(R, 1e-300))
    acc_log = float(np.mean(L[T - 1, :]))
    acc = float(np.mean(R[T - 1, :]))
    bwt_log = float(np.mean([L[T - 1, j] - L[j, j] for j in range(T - 1)]))
    ratios = [R[T - 1, j] / R[j, j] for j in range(T - 1) if R[j, j] >= 1e-13]
    F = float(np.median(ratios)) if ratios else float("nan")
    return {"ACC_log": acc_log, "ACC": acc, "BWT_log": bwt_log, "F": F}


def run_sequence(make_model, tasks: Sequence[TaskData], lr: float, variant: str = "naive",
                 B: int = 0, lam: float = 0.0, n_tasks: int = 4, seed: int = 1,
                 steps: int = STEPS, need_test: bool = True) -> Dict:
    """Train on tasks 1..n_tasks in order. Selection uses only Rval; R (test) is for reporting.
    need_test=False (selection runs) does not touch test data at all."""
    torch.manual_seed(seed)
    model = make_model()
    buf = ReplayBuffer(B, np.random.default_rng(5000 + seed)) if variant == "replay" else None
    ewc = EWC(lam) if variant == "ewc" else None
    R = np.full((n_tasks, n_tasks), np.nan)
    Rv = np.full((n_tasks, n_tasks), np.nan)
    div = False
    for i in range(n_tasks):
        tr = train_task(model, *tasks[i].fit, lr=lr, steps=steps, buffer=buf, ewc=ewc)
        div = div or tr["diverged"]
        for j in range(n_tasks):
            Rv[i, j] = rmse(model, *tasks[j].val)
            if need_test:
                R[i, j] = rmse(model, *tasks[j].test)
        if buf is not None:
            buf.add_task(*tasks[i].fit)
        if ewc is not None:
            ewc.add_task(model, tasks[i].fit[0])
    return {"R": R, "Rval": Rv, "diverged": div, "n_params": n_params(model)}


def val_criterion(seq: Dict) -> float:
    """Selection criterion on VALIDATION data only: mean log10 RMSE of the last row over trained tasks."""
    Rv = seq["Rval"]
    k = Rv.shape[0]
    return float(np.mean(np.log10(np.maximum(Rv[k - 1, :k], 1e-300))))
