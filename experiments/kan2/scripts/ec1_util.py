"""EC1 utilities split from ec1_common / run_ec1 / ec1_forecast (files <=5 KB): cell fit, N_tol
(ml-16 + A-28 (a)), cell flag ill_cond, censoring, rate, forecast, repro stamp, p4 §6 helpers."""
import json, math, subprocess, sys
import numpy as np
from minimal_kan.kan2 import lsq


def resid(B, tf, y):
    try:
        return lsq.fit_edge(B, tf, y)[1] / np.linalg.norm(y)
    except Exception:
        return math.inf


def cell(B, T, tf, tt):
    A = lsq.design(B, tf)
    s = np.linalg.svd(A, compute_uv=False)
    rk = int((s > s[0] * lsq._RCOND).sum())
    cond = float(s[0] / s[-1]) if s[-1] > 0 else math.inf
    c, _ = lsq.fit_edge(B, tf, T["f"](tf))
    r = dict(E=lsq.rel_l2(lsq.evaluate(B, c, tt), T["f"](tt))[0], cond=cond, rank_def=A.shape[1] - rk)
    for k in (1, 2):
        r["E_d%d" % k] = lsq.deriv_error(B, c, tt, T["d%d" % k](tt), k)[0]
    r["ill_cond"] = bool(cond > 1e12 or rk < A.shape[1])
    return r


def n_tol(recs, key, tau):
    """ml-16 + A-28 (a): least scan N with key<=tau, such that key<=tau at all larger scan N except
    levels flagged ill_cond; else (None, reason)."""
    sc, best = [r for r in recs if not r["aux"]], None
    for r in sorted(sc, key=lambda r: -r["N"]):
        if r[key] <= tau:
            best = r["N"]
        elif not r.get("ill_cond"):
            break
    if best is not None:
        return best, None
    bad = [r for r in sc if not r[key] <= tau]
    return None, ("ill_cond" if any(r.get("ill_cond") for r in bad) else "expressivity")


def ill_flag(recs, key, tau, N, why):
    """A-28 (a), cell flag: exception used (ill_cond scan level above N_tol with key>tau) or
    unreached because of conditioning."""
    if N is None:
        return why == "ill_cond"
    return any(r["N"] > N and not r[key] <= tau and bool(r.get("ill_cond")) for r in recs if not r["aux"])


def censor(Ns, Nx, nmax=256):
    """Plan §1: WIN iff 2Ns<=Nmax and (X unreached or Nx>=2Ns); unreached X with 2Ns>Nmax or
    both unreached -> not_comparable; otherwise outcome by A-4 ('A-4')."""
    if Ns is None or 2 * Ns > nmax:
        return "not_comparable" if Nx is None else "A-4"
    return "WIN" if Nx is None or Nx >= 2 * Ns else "A-4"


def rate(recs, key, aux):
    """E ~ C n^{-p} from levels aux; (None, None) if unusable."""
    r = {x["L"]: x for x in recs}
    if any(L not in r or r[L]["n"] is None for L in aux):
        return None, None
    r1, r2 = r[aux[0]], r[aux[1]]
    if not (1e-13 < r2[key] < r1[key]):
        return None, None
    p = math.log(r1[key] / r2[key]) / math.log(r2["n"] / r1["n"])
    return r2[key] * r2["n"] ** p, p


def forecast(C_, p, tau, off):
    """p4 §6: N = n + off, n = ceil((C/tau)^{1/p})."""
    return None if p is None or p <= 0 or off is None else math.ceil((C_ / tau) ** (1 / p)) + off


def stamp(cmd, repo, files):
    import torch
    r = subprocess.run([sys.executable, str(repo / "tools/repro_stamp.py"), "--json", "--packages",
                        "torch,numpy,scipy", "--seeds", "none (deterministic)", "--command", cmd,
                        "--files", *files], cwd=repo, capture_output=True, text=True)
    try:
        st = json.loads(r.stdout)
    except ValueError:
        st = {"error": r.stderr[-1000:], "returncode": r.returncode}
    return dict(st, torch_num_threads=torch.get_num_threads())


def R(ts, T, s, tt):
    """p4 §6: ||L f|| / ||f|| on the test grid tt; L annihilates V_phi (s=None: B, D^3)."""
    hh = 1e-6 * (T["b"] - T["a"])
    g = (T["d2"](tt + hh) - T["d2"](tt - hh)) / (2 * hh)
    if s is not None:
        th, k = T["th"] * (1 + s), ts.split(":")[0]
        c2, c1 = ((-th[0], 0.) if k == "f2" else (th[0], 0.) if k == "TE" else (0., -th[0] ** 2) if k == "es3a"
                  else (0., th[0] ** 2) if k in ("es3c", "es3d") else
                  (th[0] + th[1], th[0] * th[1]) if k == "EP" else (2 * th[0], th[0] ** 2 + th[1] ** 2))
        g = g + c2 * T["d2"](tt) + c1 * T["d1"](tt)
    return float(np.linalg.norm(g) / np.linalg.norm(T["f"](tt)))


def fc(T, Rv, k, tau, levels, off=2):
    n = max(3, math.ceil(((T["b"] - T["a"]) ** 3 * k * Rv / tau) ** (1 / 3)))
    return next((L for L in levels if L >= n + off), None)


def fm(N):
    return ">256" if N is None else str(N)
