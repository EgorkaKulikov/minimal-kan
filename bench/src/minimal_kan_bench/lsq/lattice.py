"""Selection lattices of the least-squares parameter sweep (protocol T-ML-12, r9 scheme; r11 rules) and
the lattice-distance check of the declared targets.

Ported verbatim from ``minimal_kan.bench.grant_bench.lattice12`` (the targets are defined through
this lattice, so it must not drift; tests compare both).

Selection scheme r9 (equal for every method, finding M2): stage 1 = 10 configurations along the
method's *space axis*; stage 2 = 6 configurations = winner of stage 1 with its space parameter
multiplied by ``MULT``. The space axes:

  phi_hat  family and shape parameter (B, T_gamma, H_kappa, EP (p, q), ET (mu, gamma));
           stage 2 multiplies all shape parameters of the winner by one factor; for the winner B
           stage 2 is the domain margin delta in ``DELTA2``;
  B, bspl3 domain margin delta (edge domain [-1 - delta, 1 + delta]);
  cheb     domain half-width a >= 1 (s = t / a);
  fourier  base frequency w0 (columns 1, cos(j w0 (t + 1)), sin(j w0 (t + 1)));
  rbf      width ratio.

The union "stage 1 and stage 1 x MULT" over all possible winners is the *selection lattice* of the
method. A target component on (or within 5 % of) the lattice of a method whose space contains it
exactly gives a verification cell (rule 20), not a comparison. ``phi_hat_distance`` measures the
relative distance of a target signature to the lattice of phi_hat; ``fourier_proximity`` reports the
distance of pure harmonics to the tuned Fourier harmonics k w0, k <= 3 (reported, not a gate; see
protocol T-ML-12-p9). No outcome of any run is used here.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, List, Sequence, Tuple

MIN_REL_DIST = 0.05
MAX_SHIFT = 0.20          # r10, minor m-c: |m - 1| <= 0.2 for the lattice shift of a target
MULT: Tuple[float, ...] = (0.7, 0.8, 0.9, 1.1, 1.25, 1.4)
DELTA2: Tuple[float, ...] = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3)

PHI_STAGE1: List[Dict[str, object]] = [
    {"family": "B"},
    {"family": "T", "gamma": 2.0}, {"family": "T", "gamma": 4.5}, {"family": "T", "gamma": 10.0},
    {"family": "H", "kappa": 1.0}, {"family": "H", "kappa": 3.0},
    {"family": "EP", "p": 0.5, "q": 1.5}, {"family": "EP", "p": 1.0, "q": 3.0},
    # r10 (finding N3 of plan-critique-protocols-9): ET points satisfy P-3, gamma (b - a) < pi on
    # [-1, 1] (gamma < pi / (2 (1 + delta)) with delta = 0); r9 had (0.5, 3), (1, 8), inadmissible
    # at every P. Stage-2 multiples with gamma >= pi / 2 are inadmissible and excluded (K_eff).
    {"family": "ET", "mu": 0.5, "gamma": 1.0}, {"family": "ET", "mu": 1.0, "gamma": 1.4},
]
STAGE1_AXIS: Dict[str, Tuple[float, ...]] = {
    "B": (0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4),
    "bspl3": (0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4),
    "cheb": (1.0, 1.02, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.6, 2.0),
    "fourier": (0.4, 0.55, 0.75, 1.0, 1.3, 1.6, 2.0, 2.5, 3.1, 3.9),
    "rbf": (0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.2, 1.5, 1.8, 2.2),
}
_PARAMS = {"T": ("gamma",), "H": ("kappa",), "EP": ("p", "q"), "ET": ("mu", "gamma")}


def _scaled(cfg: Dict[str, object], m: float) -> Dict[str, object]:
    out = dict(cfg)
    for k in _PARAMS.get(str(cfg["family"]), ()):
        out[k] = float(cfg[k]) * m
    return out


def phi_lattice() -> List[Dict[str, object]]:
    """Every configuration phi_hat can reach: stage 1 and stage 1 x MULT (B has no parameter)."""
    out = []
    for c in PHI_STAGE1:
        if c["family"] == "B":
            continue
        out.append(dict(c))
        out += [_scaled(c, m) for m in MULT]
    return out


def axis_lattice(method: str) -> List[float]:
    vals = set(STAGE1_AXIS[method])
    vals |= {v * m for v in STAGE1_AXIS[method] for m in MULT}
    return sorted(vals)


def _rel(x: float, y: float) -> float:
    return abs(x - y) / abs(x)


def phi_hat_distance(sig: Sequence[Tuple]) -> Tuple[float, str]:
    """Smallest relative distance of the target components to the phi_hat lattice, and where.

    sig components: ("harm", w) sin/cos(w t); ("hyp", k) sinh/cosh(k t); ("exp", r) e^{r t};
    ("damped", mu, w) e^{-mu t} sin/cos(w t). Components ("poly", d), ("kink", x0),
    ("peak", x0, width) are not parametrised by the lattice and are skipped.
    Returns (inf, "") if nothing is checked.
    """
    lat = phi_lattice()
    best, where = float("inf"), ""
    for comp in sig:
        kind = comp[0]
        for c in lat:
            fam = c["family"]
            d = None
            if kind == "harm" and fam == "T":
                d = _rel(comp[1], c["gamma"])
            elif kind == "hyp" and fam == "H":
                d = _rel(comp[1], c["kappa"])
            elif kind == "exp" and fam == "H":
                d = _rel(abs(comp[1]), c["kappa"])
            elif kind == "exp" and fam == "EP" and comp[1] < 0:
                d = min(_rel(-comp[1], c["p"]), _rel(-comp[1], c["q"]))
            elif kind == "damped" and fam == "ET" and et_admissible(c):
                d = max(_rel(comp[1], c["mu"]), _rel(comp[2], c["gamma"]))
            elif kind == "damped" and fam == "T":
                # r11 (NM1): after N3 the ET points of the lattice are restricted by P-3, so phi_hat
                # reaches a damped harmonic e^{-mu t} sin(w t) through T_gamma; w is compared with T
                d = _rel(comp[2], c["gamma"])
            if d is not None and d < best:
                best, where = d, f"{comp} ~ {c}"
    return best, where


def et_admissible(c: Dict[str, object]) -> bool:
    """P-3 for an ET lattice point on [-1, 1] (no domain margin): gamma (b - a) = 2 gamma < pi."""
    return 2.0 * float(c["gamma"]) < math.pi


# r11 (NM2): declared mechanical replacement of a base value that no shift |m - 1| <= MAX_SHIFT
# moves off the lattice. Each lattice-parametrised component is replaced, independently, by the
# midpoint (a + b) / 2 of the nearest gap (a, b) of consecutive lattice values of its kind whose
# midpoint is >= MIN_REL_DIST from both ends, i.e. (b - a) / (a + b) >= MIN_REL_DIST (relative width
# about 10 %); "nearest" = smallest |log(midpoint) - log(x)|. Only one-parameter components
# (harm, hyp, exp) are replaced; the result must pass phi_hat_distance (checked by the caller).
def kind_values(kind: str, sign: int = -1) -> List[float]:
    """Sorted lattice values against which a one-parameter component of this kind is measured."""
    lat = phi_lattice()
    if kind == "harm":
        vals = [c["gamma"] for c in lat if c["family"] == "T"]
    elif kind == "hyp":
        vals = [c["kappa"] for c in lat if c["family"] == "H"]
    elif kind == "exp":
        vals = [c["kappa"] for c in lat if c["family"] == "H"]
        if sign < 0:
            vals += [c[k] for c in lat if c["family"] == "EP" for k in ("p", "q")]
    else:
        raise ValueError(kind)
    return sorted({round(float(v), 12) for v in vals})


def gap_midpoint(x: float, values: Sequence[float]) -> float:
    """Midpoint of the nearest admissible gap (rule NM2 above)."""
    gaps = [(a, b) for a, b in zip(values[:-1], values[1:])
            if (b - a) / (a + b) >= MIN_REL_DIST - 1e-12]
    if not gaps:
        raise ValueError("no admissible gap")
    mids = [0.5 * (a + b) for a, b in gaps]
    return min(mids, key=lambda m: (abs(math.log(m) - math.log(abs(x))), m))


def fourier_proximity(sig: Sequence[Tuple], kmax: int = 3) -> float:
    """Relative distance of pure harmonics to k w0 (k <= kmax) over the Fourier lattice (report)."""
    lat = axis_lattice("fourier")
    best = float("inf")
    for comp in sig:
        if comp[0] == "harm":
            for w0, k in itertools.product(lat, range(1, kmax + 1)):
                best = min(best, _rel(comp[1], k * w0))
    return best


def first_passing(candidates: Iterable, make_sig) -> object:
    """First candidate (declared order) whose signature is >= MIN_REL_DIST from the lattice."""
    for c in candidates:
        if phi_hat_distance(make_sig(c))[0] >= MIN_REL_DIST:
            return c
    raise ValueError("no declared candidate passes the lattice check")
