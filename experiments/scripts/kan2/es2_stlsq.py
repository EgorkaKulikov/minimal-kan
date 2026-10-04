"""ES2 competitor: own numpy STLSQ (sequential thresholded ridge LSQ, as in SINDy).

Not the pysindy package (packages are not installed, assumption A-9). Dictionary: stlsq_dict
(A-23: variants grid and oracle = grid + true terms of the target; JSON stlsq.stlsq_grid|stlsq_oracle).
Columns scaled to unit l2 norm on the fit points (A-21; was unit RMS); A-21: per sweep at
most K_fit-1 active terms (largest |xi|), flag underdetermined_before_cap; ridge ALPHA (pysindy default 0.05);
ITER thresholding sweeps; final unregularized refit on the support; threshold from
threshold chosen by stlsq_select (A-22). Refinement: neighbours (REF of es24_common) of the
LMAX largest non-polynomial terms.
"""
import numpy as np
import es24_common as E
import stlsq_select as SEL
from es24_common import lsq
from stlsq_dict import POLY, TRUE, spec0, add_true, true_terms  # noqa: F401  (A-23)

ALPHA, ITER, LMAX = 0.05, SEL.ITER, 6
VARIANTS = ("grid", "oracle")
THRS = "A-22: logspace(-4,0,13)*max|c_lsq|, sparsest with val<=1.05*min"


def dic(spec, t, d=0):
    t = np.asarray(t, float)[:, None]
    ty = np.array([s[0] for s in spec])
    k, m = (np.array([s[i] for s in spec], float) for i in (1, 2))
    ex, co, si = np.exp(-k * t), np.cos(m * t), np.sin(m * t)
    if d == 0:
        P, Ee, Ec, Es = t ** k, ex, ex * co, ex * si
    else:
        P, Ee = k * t ** np.maximum(k - 1, 0), -k * ex
        Ec, Es = ex * (-k * co - m * si), ex * (-k * si + m * co)
    return np.where(ty == "p", P, np.where(ty == "e", Ee, np.where(ty == "c", Ec, Es)))


def stlsq(spec, fit, val):
    D = dic(spec, fit[0])
    s = np.linalg.norm(D, axis=0)                      # A-21: unit l2 columns
    keep = s > 1e-10
    spec, D, s = [q for q, k in zip(spec, keep) if k], D[:, keep] / s[keep], s[keep]
    Dv, n, cap = dic(spec, val[0]) / s, D.shape[1], max(D.shape[0] - 1, 1)
    xi, thr, e, und, info = SEL.select(D, fit[1], Dv, val[1], cap,
                                       lambda p, q: lsq.rel_l2(p, q)[0], ALPHA)
    nz = np.flatnonzero(xi)
    return [spec[i] for i in nz], xi[nz] / s[nz], xi[nz], thr, e, und, info


def refine(act, xn, w, m):
    g, out = 1 + w * np.linspace(-1, 1, m), set(POLY)
    top = [i for i in np.argsort(-np.abs(xn)) if act[i][0] != "p"][:LMAX]
    for i in top:
        ty, k, mm = act[i]
        out |= {(ty, k * a, mm * b) for a in g for b in (g if ty != "e" else [1.])}
    return sorted(out)


def cls_ok(act, fam, th):
    left = TRUE[fam](th)
    if len(act) != len(left):
        return False
    for ty, k, m in act:
        j = next((j for j, (u, kk, mm) in enumerate(left) if u == ty and (
            k == kk if ty == "p" else abs(k / kk - 1) < .05 and (ty == "e" or abs(m / mm - 1) < .05))),
            None)
        if j is None:
            return False
        left.pop(j)
    return True


def stlsq_variant(Tg, parts, oracle):
    """A-23: oracle=True adds the true terms of the target to the coarse and refined dictionaries."""
    (fit, val, test), fam, th = parts, Tg["fam"], Tg["th"]
    td, out = np.linspace(Tg["a"], Tg["b"], 2001), {}
    act, xi, xn, thr, e, und, info = stlsq(spec0(fam, th, oracle), fit, val)
    for stage in ("coarse", "refined"):
        if stage == "refined":
            for w, m in E.REF:
                sp = refine(act, xn, w, m)
                act, xi, xn, thr, e, und, info = stlsq(add_true(sp, fam, th) if oracle else sp, fit, val)
        top = sorted(zip(act, xi), key=lambda z: -abs(z[1]))[:8]
        out[stage] = dict(n_terms=len(act), thr=thr, tau_sel=thr, tau_rel=info["tau_rel"],
                          n_tau_ok=info["n_tau_ok"], sweeps=info["sweeps"], tau_path=info["path"], val_err=e, cls_ok=cls_ok(act, fam, th),
                          underdetermined_before_cap=und, k_fit=len(fit[0]),
                          terms=[[a[0], round(float(a[1]), 4), round(float(a[2]), 4), float(c)]
                                 for a, c in top],
                          E_test=lsq.rel_l2(dic(act, test[0]) @ xi, Tg["f"](test[0]))[0],
                          E_d1=lsq.rel_l2(dic(act, td, 1) @ xi, Tg["df"](td))[0])
    return out


def stlsq_cell(Tg, parts):
    """A-23: JSON rec["stlsq"] = {"stlsq_grid": {coarse, refined}, "stlsq_oracle": {coarse, refined}}."""
    return {f"stlsq_{v}": stlsq_variant(Tg, parts, v == "oracle") for v in VARIANTS}
