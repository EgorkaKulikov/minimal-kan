"""A-23: STLSQ dictionaries for the ES2 baseline (plans/experiment-plan-ES2.md, "Поправка A-23").

grid: {1,t,t^2,t^3, e^{-kt}, e^{-kt}cos mt, e^{-kt}sin mt}; k = decay axis of
es24_common.GRID[fam], m = beta axis of GRID["ET"] (same density as the candidates).
oracle: grid + non-polynomial true terms of the target at theta* (TRUE = bases of
kan2.families: ET (1, e^{-at}cos bt, e^{-at}sin bt), EP (1, e^{-pt}, e^{-qt}), TE (1, t, e^{-lt}));
a true term is not added if the dictionary already contains it (relative tolerance RT).
"""
import es24_common as E

POLY = [("p", float(d), 0.) for d in range(4)]
TRUE = {"ET": lambda t: [("p", 0, 0), ("c", t[0], t[1]), ("s", t[0], t[1])],
        "EP": lambda t: [("p", 0, 0), ("e", t[0], 0), ("e", t[1], 0)],
        "TE": lambda t: [("p", 0, 0), ("p", 1, 0), ("e", t[0], 0)]}
RT = 1e-9


def true_terms(fam, th):
    """Non-polynomial terms of the target (its polynomial part is contained in POLY)."""
    return [(ty, float(k), float(m)) for ty, k, m in TRUE[fam](th) if ty != "p"]


def _has(spec, q):
    return any(s[0] == q[0] and abs(s[1] - q[1]) <= RT * abs(q[1])
               and abs(s[2] - q[2]) <= RT * max(abs(q[2]), 1.) for s in spec)


def add_true(spec, fam, th):
    """spec + true terms of the target not yet in spec (no duplicates)."""
    out = list(spec)
    for q in true_terms(fam, th):
        if not _has(out, q):
            out.append(q)
    return out


def spec0(fam, th=None, oracle=False):
    ks, ms = E.GRID[fam][0], E.GRID["ET"][1]
    sp = POLY + [("e", float(k), 0.) for k in ks] + [
        (s, float(k), float(m)) for s in "cs" for k in ks for m in ms]
    return add_true(sp, fam, th) if oracle else sp
