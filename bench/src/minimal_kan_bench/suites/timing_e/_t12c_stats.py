"""Statistics and verdict rules of the edge-evaluation-cost study (former ``analyse12c.py``, protocol
T-ML-12c-p2 §5 with the p3/p4 amendments; frozen before the timing run).  Unchanged rules: sign test,
Holm over HC-train / HC-inf, n >= N_MIN, equivalence band, sign-method CI, crossover K*."""
from __future__ import annotations

from ...common.formatting import binom_two_sided as _binom_core

import math
from typing import Dict, List, Optional

from ._t12c_plan import GLOBAL, k_per_edge

TIMING_OF = {"cheb": ("cheb_loop", "cheb_vec"), "fourier": ("fourier",), "fourier_per": ("fourier",),
             "rbf": ("rbf",), "bspl3": ("bspl3_s",), "phi_hat": ("phi_hat",)}
BAND = (0.8, 1.25)
N_MIN = 7
NOISE_SHARE_MAX = 0.20
STATS = ("min", "cpu_min", "med")


def binom_two_sided(s, n):
    return _binom_core(s, n)   # core stats (common.formatting.binom_two_sided)


def threshold(n, alpha) -> Optional[int]:
    for s in range((n + 1) // 2, n + 1):
        if binom_two_sided(s, n) < alpha:
            return s
    return None


def sign_ci(rs, level=0.95):
    rs = sorted(rs)
    n = len(rs)
    if n == 0:
        return None
    a = (1 - level) / 2
    k = 0
    while k + 1 <= n and sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n <= a:
        k += 1
    return [rs[0], rs[-1]] if k == 0 else [rs[k - 1], rs[n - k]]


def median(v):
    v = sorted(v)
    n = len(v)
    return None if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))


def cost(times, base, K, d, family=None, which=1):
    vals = [times.get((m, family if m.startswith("phi_hat") else None, K, d)) for m in TIMING_OF[base]]
    # A minimum over competing implementations is unknown if even one
    # required implementation was not measured or has an invalid duration.
    if any(v is None or not math.isfinite(v[which]) or v[which] <= 0 for v in vals):
        return None
    return min(v[which] for v in vals)


def analyse(times, cells, fam_of, eps, which, block_times=None) -> List[Dict]:
    rows = []
    for t in sorted({t for (t, m, e) in cells if t.startswith("c_") and e == eps}):
        cp = cells.get((t, "phi_hat", eps))
        row = {"target": t, "eps": eps}
        if block_times is not None:
            times = block_times.get((t, eps), {})
        if cp is None or cp["node"] is None:
            row["note"] = "phi_hat did not reach eps (excluded, no sign)"
            rows.append(row)
            continue
        Kp = k_per_edge("phi_hat", cp["node"], cp["dim"])
        c_phi = cost(times, "phi_hat", Kp, cp["dim"], fam_of.get((t, cp["node"]), "T"), which)
        rivals, missing = {}, []
        for b in GLOBAL:
            cb = cells.get((t, b, eps))
            if cb is None or cb["node"] is None:
                continue
            Kb = k_per_edge(b, cb["node"], cb["dim"])
            cc = cost(times, b, Kb, cb["dim"], None, which)
            if cc is not None:
                rivals[b] = (cc, Kb, cb["node"])
            else:
                missing.append(b)
        row.update({"phi_node": cp["node"], "phi_K": Kp, "phi_cost": c_phi, "per_base": {
            b: {"cost": v[0], "K": v[1], "P": v[2], "r": (v[0] / c_phi if c_phi else None)}
            for b, v in rivals.items()}})
        if missing:
            row["note"] = "rival timing missing (excluded): " + ", ".join(missing)
            rows.append(row)
            continue
        if not rivals:
            row["note"] = "no global base reached eps (excluded, conservative)"
            rows.append(row)
            continue
        if c_phi is None:
            row["note"] = "phi_hat timing missing (excluded)"
            rows.append(row)
            continue
        b, (cc, Kb, Pb) = min(rivals.items(), key=lambda kv: kv[1][0])
        r = cc / c_phi
        row.update({"rival": b, "r": r, "sign": (r > 1) - (r < 1)})
        cb3 = cells.get((t, "bspl3", eps))
        if cb3 is not None and cb3["node"] is not None:
            K3 = k_per_edge("bspl3", cb3["node"], cb3["dim"])
            c3 = cost(times, "bspl3", K3, cb3["dim"], None, which)
            if c3 is not None:
                row["HC_B"] = {"r": c3 / c_phi, "sign": (c3 > c_phi) - (c3 < c_phi), "K": K3}
        rows.append(row)
    return rows


def verdict(rows, alpha) -> Dict:
    used = [x for x in rows if x.get("sign") in (-1, 1)]
    n = len(used)
    plus = sum(1 for x in used if x["sign"] == 1)
    rs = [x["r"] for x in rows if x.get("r") is not None]
    out = {"n": n, "plus": plus, "minus": n - plus, "median_r": median(rs), "ci95": sign_ci(rs),
           "p": binom_two_sided(max(plus, n - plus), n) if n else None, "alpha": alpha,
           "threshold": threshold(n, alpha) if n >= N_MIN else None}
    ci = out["ci95"]
    if n < N_MIN:
        out["outcome"] = "not testable (n < 7)"
    elif out["p"] < alpha:
        out["outcome"] = "win" if plus > n - plus else "loss"
    elif ci and BAND[0] <= ci[0] and ci[1] <= BAND[1]:
        out["outcome"] = "equivalence"
    else:
        out["outcome"] = "difference not established"
    return out
